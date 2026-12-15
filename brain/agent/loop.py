"""The agent loop: model writes code -> sandbox runs it -> model continues."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable

from brain.actions import ActionError, ActionRegistry, LoopLimits, render_action_instructions
from brain.config.schema import BrainConfig
from brain.helpers import HelperContext, reference
from brain.models import Message, ModelRouter
from brain.models.types import Completion
from brain.sandbox import Sandbox, SandboxResult, run_snippet
from brain.sessions.store import record_executed_code, set_session_action
from brain.writes import SessionWriteReport, session_write_report

from .conversation import ContextManager, Conversation, Summarizer, truncate_middle
from .prompts import (BASE_PROMPT, FORCE_FINAL, GATHER_PROMPT, NO_CODE_NOTE, REASONER_PROMPT, parse_reply)
from .topic_context import build_topic_context

log = logging.getLogger("brain.agent")


@dataclass
class AgentTask:
    instructions: str = ""                    # action-specific system instructions
    topic: str | None = None
    role_overrides: dict[str, str] | None = None   # per-action role -> profile
    profile: str | None = None                # per-chat model override (all roles)
    two_phase: bool | None = None             # None: use agent.two_phase from config
    session_id: int | None = None
    on_event: Callable[[dict], None] | None = None
    action: str | None = None                 # optional action id from ActionRegistry
    allowed_helpers: list[str] | str | None = None
    include_writes: bool = False
    default_role: str = "reasoner"
    loop_limits: LoopLimits | None = None


@dataclass
class Step:
    kind: str            # "code" | "final" | "error" | "forced"
    iteration: int
    role: str
    code: str = ""
    result: dict | None = None
    text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class AgentResult:
    text: str
    stop_reason: str     # final | max_iterations | max_tokens | max_time | errors
    iterations: int
    input_tokens: int
    output_tokens: int
    duration_s: float
    steps: list[Step] = field(default_factory=list)
    evidence: str | None = None
    compressed: bool = False
    write_report: SessionWriteReport | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class _Budget:
    def __init__(self, s, clock):
        self.s, self.clock, self.t0 = s, clock, clock()
        self.input = self.output = self.iterations = 0

    def add(self, c: Completion) -> None:
        self.input += c.usage.input_tokens
        self.output += c.usage.output_tokens

    @property
    def total(self) -> int:
        return self.input + self.output

    def exhausted(self) -> str | None:
        if self.iterations >= self.s.max_iterations:
            return "max_iterations"
        if self.total >= self.s.max_total_tokens:
            return "max_tokens"
        if self.clock() - self.t0 >= self.s.max_wall_s:
            return "max_time"
        return None


def format_result(res: SandboxResult, max_error_chars: int) -> str:
    if res.ok:
        head = f"[run ok, {res.duration_ms}ms]"
        out = res.stdout if res.stdout.strip() else "(no output)"
        text = f"{head}\n{out}"
        if res.stderr.strip():
            text += "\n[stderr]\n" + truncate_middle(res.stderr, max_error_chars)
    else:
        text = f"[run FAILED: {res.error_type}: {(res.error or '')[:300]}]"
        if res.stdout.strip():
            text += "\n[stdout before the failure]\n" + res.stdout
        if res.stderr.strip():
            text += "\n[stderr]\n" + res.stderr[-max_error_chars:]
        if res.violations:
            text += "\n[blocked operations] " + "; ".join(res.violations[:5])
        text += "\nFix the problem and try again, or answer with what you already have."
    return text


class AgentLoop:
    def __init__(self, router: ModelRouter, helper_ctx: HelperContext, sandbox: Sandbox | None = None,
                 cfg: BrainConfig | None = None, summarizer: Summarizer | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.router, self.hctx = router, helper_ctx
        self.cfg = cfg or helper_ctx.cfg
        self.sandbox = sandbox
        self.clock = clock
        self._task: AgentTask | None = None
        self.ctxm = ContextManager(self.cfg.agent, summarizer or self._model_summarizer)

    # ---- public -------------------------------------------------------------
    def ask(self, conv: Conversation, text: str, task: AgentTask | None = None) -> AgentResult:
        conv.add_user(text)
        return self.run(conv, task)

    def run_action(self, conv: Conversation, text: str, action: str = "ask", **task_kw) -> AgentResult:
        """Convenience entry point to run a named action from ActionRegistry."""
        return self.ask(conv, text, AgentTask(action=action, **task_kw))

    def _resolve_action_task(self, task: AgentTask) -> AgentTask:
        if not task.action:
            return task
        act = ActionRegistry.from_config(self.cfg).get(task.action)
        if act.requires_topic and not task.topic:
            raise ActionError(f"action {act.id!r} requires a topic")
        if task.session_id is not None and self.hctx.conn is not None:
            set_session_action(self.hctx.conn, task.session_id, act.id)
        action_instr = render_action_instructions(act, topic=task.topic)
        extra_instr = task.instructions.strip()
        combined_instr = (
            f"{action_instr}\n\n{extra_instr}" if (action_instr and extra_instr) else (action_instr or extra_instr)
        )
        merged_roles = {**act.model_roles, **(task.role_overrides or {})}
        if task.two_phase is not None:
            two_phase = task.two_phase
        else:
            two_phase = act.loop_mode == "two_phase"
            if (
                two_phase
                and not task.profile
                and "retriever" not in merged_roles
                and "retriever" not in self.cfg.models.roles
            ):
                two_phase = False
        return AgentTask(
            instructions=combined_instr,
            topic=task.topic,
            role_overrides=merged_roles or None,
            profile=task.profile,
            two_phase=two_phase,
            session_id=task.session_id,
            on_event=task.on_event,
            action=act.id,
            allowed_helpers=task.allowed_helpers if task.allowed_helpers is not None else act.effective_allowed_helpers,
            include_writes=task.include_writes or act.include_writes,
            default_role=act.default_role if task.default_role == "reasoner" else task.default_role,
            loop_limits=task.loop_limits or act.loop_limits,
        )

    def run(self, conv: Conversation, task: AgentTask | None = None) -> AgentResult:
        """Answer the last user message in ``conv`` (mutates it: code, outputs, answer)."""
        task = self._resolve_action_task(task or AgentTask())
        self._task = task
        if task.session_id is not None:
            self.hctx.session_id = task.session_id
        if task.on_event is not None and self.hctx.approval_broker.on_event is None:
            self.hctx.approval_broker.on_event = task.on_event
        s = task.loop_limits.apply(self.cfg.agent) if task.loop_limits else self.cfg.agent
        budget = _Budget(s, self.clock)
        two_phase = s.two_phase if task.two_phase is None else task.two_phase
        prev_default_topic = self.hctx.default_topic
        self.hctx.default_topic = task.topic if task.topic is not None else prev_default_topic
        try:
            first_user_msg = next(
                (t.content for t in (*conv.archived, *conv.turns) if t.kind == "user"),
                None,
            )
            topic_ctx = build_topic_context(
                self.hctx,
                task.topic,
                s.index_context_chars,
                s.past_summaries_chars,
                first_user_message=first_user_msg,
                summary_budget_tokens=self.cfg.sessions.summary_budget_tokens,
            )
            steps: list[Step] = []
            compressed_before = len(conv.archived)
            evidence = None
            if two_phase:
                scratch = conv.copy()
                sysmsgs = self._system(GATHER_PROMPT, task, topic_ctx, helpers=True)
                pack, reason, _ = self._loop(scratch, task, "retriever", sysmsgs, budget, steps, s)
                evidence = truncate_middle(pack, s.evidence_max_chars)
                if len(scratch.archived) > compressed_before:  # gathering compressed older turns
                    kept = {id(t) for t in scratch.turns}
                    conv.summary, conv.archived = scratch.summary, scratch.archived
                    conv.turns = [t for t in conv.turns if id(t) in kept]
                conv.add_evidence("[evidence pack from the retrieval stage]\n" + evidence)
                sysmsgs = self._system(REASONER_PROMPT, task, topic_ctx, helpers=False)
                text = self._answer_once(conv, task, "reasoner", sysmsgs, budget, steps)
                stop = "final" if reason == "final" else reason
            else:
                single_role = task.default_role
                if (
                    single_role != "reasoner"
                    and not task.profile
                    and single_role not in (task.role_overrides or {})
                    and single_role not in self.cfg.models.roles
                ):
                    single_role = "reasoner"
                sysmsgs = self._system(BASE_PROMPT, task, topic_ctx, helpers=True)
                text, stop, _ = self._loop(conv, task, single_role, sysmsgs, budget, steps, s)
            write_report = None
            if task.session_id is not None and self.hctx.conn is not None:
                wr = session_write_report(self.hctx.conn, task.session_id)
                if not wr.is_empty:
                    write_report = wr
            return AgentResult(text, stop, budget.iterations, budget.input, budget.output,
                               self.clock() - budget.t0, steps, evidence,
                               compressed=len(conv.archived) > compressed_before,
                               write_report=write_report)
        finally:
            self.hctx.default_topic = prev_default_topic

    # ---- prompt building ----------------------------------------------------
    def _system(self, template: str, task: AgentTask, topic_ctx: str, helpers: bool) -> list[Message]:
        if helpers:
            ref = reference(include_writes=task.include_writes, allowed=task.allowed_helpers)
            base = template.format(helper_reference=ref)
        else:
            base = template
        if task.instructions.strip():
            base += "\n\n## Task instructions\n" + task.instructions.strip()
        # stable prefix first, both blocks are cache breakpoints
        return [Message("system", base, cache=True), Message("system", topic_ctx, cache=True)]

    # ---- one model call -----------------------------------------------------
    def _call(self, conv: Conversation, task: AgentTask, role: str, sysmsgs: list[Message],
              budget: _Budget) -> Completion:
        self.ctxm.compress_if_needed(conv, sysmsgs)
        msgs = self.ctxm.render(conv, sysmsgs)
        stream_cb = (
            (lambda chunk: task.on_event({"type": "token", "role": role, "text": chunk}))  # type: ignore[misc]
            if task.on_event is not None
            else None
        )
        comp = self.router.complete(
            role,
            msgs,
            profile=task.profile,
            role_overrides=task.role_overrides,
            session_id=task.session_id,
            on_text=stream_cb,
        )
        budget.add(comp)
        log.info("agent call %d role=%s: history~%d tokens, in=%d out=%d (run total %d)",
                 budget.iterations + 1, role, self.ctxm.history_tokens(conv, sysmsgs),
                 comp.usage.input_tokens, comp.usage.output_tokens, budget.total)
        return comp

    def _emit(self, task: AgentTask, **ev) -> None:
        if task.on_event:
            task.on_event(ev)

    def _model_summarizer(self, previous: str, older_text: str) -> str:
        task = self._task or AgentTask()
        prompt = ("Update the running summary of a conversation between a user and a personal AI assistant. "
                  "Keep facts, decisions, file paths, names and open questions; drop chatter and raw tool output. "
                  f"At most {self.cfg.agent.summary_max_chars // 5} words.")
        user = (f"Previous summary:\n{previous or '(none)'}\n\nOlder turns to fold in:\n{older_text}\n\n"
                "Write the new summary only.")
        comp = self.router.complete("summarizer", [Message("system", prompt), Message("user", user)],
                                    profile=None, role_overrides=task.role_overrides, session_id=task.session_id)
        return comp.text

    # ---- the loop -----------------------------------------------------------
    def _loop(self, conv: Conversation, task: AgentTask, role: str, sysmsgs: list[Message],
              budget: _Budget, steps: list[Step], s=None) -> tuple[str, str, int]:
        s = s or self.cfg.agent
        errors = 0
        seen_code: set[str] = set()
        while True:
            reason = budget.exhausted()
            if reason:
                return self._force_final(conv, task, role, sysmsgs, budget, steps, reason), reason, budget.iterations
            comp = self._call(conv, task, role, sysmsgs, budget)
            budget.iterations += 1
            reply = parse_reply(comp.text)
            it = budget.iterations
            if reply.kind == "final":
                final_text = reply.final
                if not final_text and comp.stop_reason in ("refusal", "content_filter"):
                    final_text = f"Model refused to answer ({comp.stop_reason})."
                conv.add_assistant(comp.text)
                steps.append(Step("final", it, role, text=final_text, input_tokens=comp.usage.input_tokens,
                                  output_tokens=comp.usage.output_tokens))
                self._emit(task, type="final", text=final_text)
                return final_text, "final", it
            conv.add_assistant(comp.text, code=reply.code)
            if reply.kind == "malformed":
                errors += 1
                feedback = "[error] Your `python run` block was not closed with ``` . " + NO_CODE_NOTE
                steps.append(Step("error", it, role, text=feedback))
            elif reply.code.strip() in seen_code:
                errors += 1
                feedback = ("[error] You already ran exactly this code; its output is above. "
                            "Use it, try something different, or give the final answer.")
                steps.append(Step("error", it, role, code=reply.code, text=feedback))
            else:
                seen_code.add(reply.code.strip())
                self._emit(task, type="code", code=reply.code)
                res = run_snippet(self.hctx, reply.code, self.sandbox, allowed_helpers=task.allowed_helpers)
                feedback = format_result(res, s.max_error_chars)
                if reply.extra_blocks:
                    feedback += f"\n[note] only the first python run block was executed ({reply.extra_blocks} ignored)."
                errors = 0 if res.ok else errors + 1
                steps.append(Step("code", it, role, code=reply.code, result=res.to_dict(),
                                  input_tokens=comp.usage.input_tokens, output_tokens=comp.usage.output_tokens))
                if task.session_id is not None and self.hctx.conn is not None:
                    record_executed_code(
                        self.hctx.conn,
                        task.session_id,
                        iteration=it,
                        role=role,
                        code=reply.code,
                        ok=res.ok,
                        stdout=res.stdout,
                        stderr=res.stderr,
                        error=res.error,
                        duration_ms=res.duration_ms,
                    )
                self._emit(
                    task,
                    type="result",
                    iteration=it,
                    role=role,
                    ok=res.ok,
                    error_type=res.error_type,
                    error=res.error,
                    stdout=res.stdout,
                    stderr=res.stderr,
                    truncated=res.truncated,
                    duration_ms=res.duration_ms,
                )
            conv.add_tool(feedback)
            if errors >= s.max_consecutive_errors:
                return (self._force_final(conv, task, role, sysmsgs, budget, steps, "errors"), "errors",
                        budget.iterations)

    def _force_final(self, conv, task, role, sysmsgs, budget, steps, reason: str) -> str:
        """Limit hit: ask once for the best answer from what was gathered."""
        conv.add_tool(FORCE_FINAL.format(reason=reason))
        try:
            comp = self._call(conv, task, role, sysmsgs, budget)
        except Exception as e:
            text = f"I could not finish ({reason}) and the model call failed: {e}"
            conv.add_assistant(text)
            steps.append(Step("forced", budget.iterations, role, text=text))
            return text
        budget.iterations += 1
        reply = parse_reply(comp.text)
        text = reply.final if reply.kind == "final" else (
            "I ran out of budget before finishing. Last thoughts: "
            + comp.text.split("```")[0].strip()[:1000])
        conv.add_assistant(comp.text)
        steps.append(Step("forced", budget.iterations, role, text=text, input_tokens=comp.usage.input_tokens,
                          output_tokens=comp.usage.output_tokens))
        self._emit(task, type="final", text=text, stop_reason=reason)
        return text

    def _answer_once(self, conv, task, role, sysmsgs, budget, steps) -> str:
        comp = self._call(conv, task, role, sysmsgs, budget)
        budget.iterations += 1
        reply = parse_reply(comp.text)
        text = reply.final if reply.kind == "final" else comp.text.split("```")[0].strip()
        if not text and comp.stop_reason in ("refusal", "content_filter"):
            text = f"Model refused to answer ({comp.stop_reason})."
        conv.add_assistant(comp.text)
        steps.append(Step("final", budget.iterations, role, text=text, input_tokens=comp.usage.input_tokens,
                          output_tokens=comp.usage.output_tokens))
        self._emit(task, type="final", text=text)
        return text
