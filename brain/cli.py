"""brain command-line entry point."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from brain.config import ConfigError, load_config
from brain.index import Scanner, open_db, search, status_counts
from brain.fs import RepoError, TopicResolver, find_repo_files, load_repos_file
from brain.observability import configure_logging


def cmd_config_check(args: argparse.Namespace, out=None) -> int:
    out = out or sys.stdout
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    def p(s: str = "") -> None:
        print(s, file=out)

    root = cfg.drive_root
    p(f"drive_root : {root}" + ("" if root.is_dir() else "  (MISSING)"))
    p(f"service_dir: {cfg.service_dir}")
    p(f"db_path    : {cfg.db_path}")
    p(f"categories : {', '.join(cfg.categories)}")
    p("sources:")
    for s in cfg.sources:
        d = root / s
        p(f"  - {s}: {d}" + ("" if d.is_dir() else "  (missing)"))

    resolver = TopicResolver(cfg)
    p("topics:")
    for cat in cfg.categories:
        present = [s for s in cfg.sources if (root / s / cat).is_dir()]
        p(f"  {cat}  [{', '.join(present) or 'none'}]")
        for t in resolver.walk_topics(cat):
            r = resolver.resolve_topic(t)
            depth = t.count("/")
            p(f"  {'  ' * depth}{t.split('/')[-1]}  [{', '.join(r.sources)}]")

    p("repos.yaml files:")
    files: list[Path] = []
    for s in cfg.sources:
        files += find_repo_files(root / s, cfg.rule_for("", s).ignore)
    rc = 0
    if not files:
        p("  (none)")
    for f in files:
        topic = resolver.path_to_topic(f.parent)
        label = f"{topic[0]}:{topic[1]}" if topic else str(f.parent)
        try:
            repos = load_repos_file(f)
        except RepoError as e:
            p(f"  {label}: INVALID - {e}")
            rc = 1
            continue
        p(f"  {label}")
        for r in repos:
            where = "local" if r.use_local else "remote-read (read-only)"
            p(f"    - {r.name} [{where}] {r.local_path or ''} {r.remote or ''}".rstrip())
    return rc


def cmd_scan(args: argparse.Namespace, out=None) -> int:
    out = out or sys.stdout
    try:
        cfg = load_config(args.config)
        conn = open_db(cfg.db_path)
        rep = Scanner(cfg, conn).scan(topic=args.topic)
    except (ConfigError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    for c in rep.changes[: args.limit]:
        print(f"  {c.change:8} {c.source}/{c.rel_path}", file=out)
    if len(rep.changes) > args.limit:
        print(f"  ... {len(rep.changes) - args.limit} more", file=out)
    for e in rep.errors:
        print(f"  warning: {e}", file=out)
    print(f"new={rep.new} changed={rep.changed} deleted={rep.deleted} unchanged={rep.unchanged} "
          f"folders_changed={len(rep.folders_changed)} ({rep.duration_s:.2f}s)", file=out)
    return 0


def cmd_status(args: argparse.Namespace, out=None) -> int:
    out = out or sys.stdout
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    counts = status_counts(open_db(cfg.db_path), depth=args.depth)
    if not counts:
        print("nothing pending", file=out)
    for topic, c in counts.items():
        print(f"{topic:40} new={c['new']} changed={c['changed']} deleted={c['deleted']}", file=out)
    return 0


def cmd_search(args: argparse.Namespace, out=None) -> int:
    out = out or sys.stdout
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    hits = search(open_db(cfg.db_path), " ".join(args.query), topic=args.topic,
                  source=args.source, kind=args.kind, limit=args.limit)
    for h in hits:
        print(f"{h.source}/{h.rel_path} [{h.kind}]\n    {h.snippet}", file=out)
    return 0


def cmd_helpers(args: argparse.Namespace, out=None) -> int:
    from brain.helpers import estimate_tokens, reference

    out = out or sys.stdout
    text = reference(include_writes=args.writes)
    print(text, file=out)
    print(f"\n[~{estimate_tokens(text)} tokens]", file=out)
    return 0


def cmd_run(args: argparse.Namespace, out=None) -> int:
    from brain.helpers import HelperContext
    from brain.sandbox import make_sandbox, run_snippet

    out = out or sys.stdout
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if args.file:
        code = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8")
    elif args.code:
        code = args.code
    else:
        print("ERROR: give code or --file", file=sys.stderr)
        return 2
    ctx = HelperContext(cfg, open_db(cfg.db_path))
    res = run_snippet(ctx, code, make_sandbox(cfg, "docker" if args.docker else None))
    if res.stdout:
        print(res.stdout, end="" if res.stdout.endswith("\n") else "\n", file=out)
    if res.stderr:
        print("--- stderr ---\n" + res.stderr, file=out)
    print(f"[ok={res.ok} error_type={res.error_type} truncated={res.truncated} {res.duration_ms}ms]", file=out)
    return 0 if res.ok else 1


def _print_run_report(rep, out) -> int:
    for e in rep.errors:
        print(f"  error: {e}", file=out)
    cost = f"${rep.estimated_cost_usd:.5f}" if rep.estimated_cost_usd is not None else "n/a"
    print(
        f"{rep.kind}: folders={rep.folders_indexed} files={rep.files_processed} "
        f"ocr_pages={rep.pages_ocr} repos={rep.repos_indexed} "
        f"tokens={rep.tokens_in}+{rep.tokens_out} cost={cost} "
        f"errors={len(rep.errors)} ({rep.duration_s:.2f}s)",
        file=out,
    )
    return 1 if rep.errors else 0


def cmd_init(args: argparse.Namespace, out=None) -> int:
    from brain.indexing import IndexingPipeline, format_dry_run
    from brain.models import ModelRouter

    out = out or sys.stdout
    try:
        cfg = load_config(args.config)
        conn = open_db(cfg.db_path)
        router = ModelRouter(cfg, conn)
        pipe = IndexingPipeline(cfg, conn, router)

        def confirm(plan) -> bool:
            print(format_dry_run(plan), file=out)
            if args.yes:
                return True
            if not sys.stdin.isatty():
                print("Skipping OCR in non-interactive mode (pass --yes to confirm).", file=out)
                return False
            print("Proceed with OCR? [y/N]: ", end="", flush=True, file=out)
            ans = sys.stdin.readline().strip().lower()
            return ans in ("y", "yes")

        rep = pipe.init(
            topic=args.topic,
            run_ocr_step=not args.no_ocr,
            confirm_ocr=None if args.yes else confirm,
            force=args.force,
        )
    except (ConfigError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return _print_run_report(rep, out)


def cmd_update(args: argparse.Namespace, out=None) -> int:
    from brain.indexing import IndexingPipeline
    from brain.models import ModelRouter

    out = out or sys.stdout
    try:
        cfg = load_config(args.config)
        conn = open_db(cfg.db_path)
        router = ModelRouter(cfg, conn)
        rep = IndexingPipeline(cfg, conn, router).update(topic=args.topic, force=args.force)
    except (ConfigError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return _print_run_report(rep, out)


def cmd_index(args: argparse.Namespace, out=None) -> int:
    from brain.indexing import IndexingPipeline
    from brain.models import ModelRouter

    out = out or sys.stdout
    try:
        cfg = load_config(args.config)
        conn = open_db(cfg.db_path)
        router = ModelRouter(cfg, conn)
        rep = IndexingPipeline(cfg, conn, router).index_folder(args.folder, detail=args.detail)
    except (ConfigError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return _print_run_report(rep, out)


def cmd_ocr(args: argparse.Namespace, out=None) -> int:
    from brain.indexing import IndexingPipeline, format_dry_run
    from brain.models import ModelRouter

    out = out or sys.stdout
    try:
        cfg = load_config(args.config)
        conn = open_db(cfg.db_path)
        router = ModelRouter(cfg, conn)
        plan, rep = IndexingPipeline(cfg, conn, router).ocr(
            topic=args.topic, dry_run=args.dry_run, force=args.force
        )
    except (ConfigError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if args.dry_run or rep is None:
        print(format_dry_run(plan), file=out)
        return 1 if plan.errors else 0
    return _print_run_report(rep, out)


def cmd_schedule_status(args: argparse.Namespace, out=None) -> int:
    from brain.indexing import DailyScheduler

    out = out or sys.stdout
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    st = DailyScheduler(cfg).status()
    print(f"enabled   : {st['enabled']}", file=out)
    print(f"daily_time: {st['daily_time']}", file=out)
    print(f"next_run  : {st['next_run_at'] or 'disabled'}", file=out)
    return 0


def cmd_schedule_run(args: argparse.Namespace, out=None) -> int:
    import time
    from brain.indexing import DailyScheduler

    out = out or sys.stdout
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    sched = DailyScheduler(cfg)
    if not sched.start():
        print("Scheduler is disabled in config (scheduler.enabled: false).", file=out)
        return 0
    print(f"Scheduler running (daily at {cfg.scheduler.daily_time}). Press Ctrl+C to stop.", file=out)
    try:
        while sched.is_running:
            time.sleep(1.0)
    except KeyboardInterrupt:
        sched.stop()
    return 0


def cmd_schedule_cron(args: argparse.Namespace, out=None) -> int:
    from brain.indexing import cron_snippet

    out = out or sys.stdout
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    cfg_path = Path(args.config).resolve() if args.config else None
    print(cron_snippet(cfg, cfg_path), file=out)
    return 0


def _actions_registry(config_path: str | None):
    from brain.actions import ActionRegistry

    if config_path:
        cfg = load_config(config_path)
        return ActionRegistry.from_config(cfg)
    try:
        cfg = load_config(None)
        return ActionRegistry.from_config(cfg)
    except ConfigError:
        return ActionRegistry()


def cmd_actions_list(args: argparse.Namespace, out=None) -> int:
    from brain.actions import ActionError

    out = out or sys.stdout
    try:
        reg = _actions_registry(args.config)
        actions = reg.list(include_disabled=args.all)
    except (ConfigError, ActionError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if not actions:
        print("No actions found.", file=out)
        return 0
    for a in actions:
        state = "enabled" if a.enabled else "disabled"
        print(f"{a.id:14} [{state:8}] ({a.loop_mode}) - {a.description}", file=out)
    return 0


def cmd_actions_show(args: argparse.Namespace, out=None) -> int:
    from brain.actions import ActionError

    out = out or sys.stdout
    try:
        reg = _actions_registry(args.config)
        a = reg.get(args.action_id, allow_disabled=True)
    except (ConfigError, ActionError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(f"id             : {a.id}", file=out)
    print(f"name           : {a.name}", file=out)
    print(f"enabled        : {a.enabled}", file=out)
    print(f"loop_mode      : {a.loop_mode}", file=out)
    print(f"knowledge_bound: {a.knowledge_bound}", file=out)
    print(f"requires_topic : {a.requires_topic}", file=out)
    print(f"allowed_helpers: {a.effective_allowed_helpers}", file=out)
    print(f"description    : {a.description}", file=out)
    return 0


def _cli_approval_decider(out):
    def _decide(req) -> bool:
        p = req.payload
        print(f"\n[approval required: {req.action}]", file=out)
        if p.get("path"):
            print(f"Path: {p['path']}", file=out)
        if p.get("repo"):
            print(f"Repo: {p['repo']} (branch: {p.get('branch')})", file=out)
        if p.get("reason"):
            print(f"Reason: {p['reason']}", file=out)
        if p.get("reasons"):
            print(f"Warnings: {', '.join(p['reasons'])}", file=out)
        if p.get("diff"):
            print(p["diff"], file=out)
        if not sys.stdin.isatty():
            print("Non-interactive mode: rejecting approval request.", file=out)
            return False
        print("Approve? [y/N]: ", end="", flush=True, file=out)
        return sys.stdin.readline().strip().lower() in ("y", "yes")

    return _decide


def _run_agent_action(args: argparse.Namespace, action_id: str, question_parts: list[str], out) -> int:
    from brain.agent import AgentLoop, AgentTask, Conversation
    from brain.helpers import HelperContext
    from brain.models import ModelRouter
    from brain.writes import ApprovalBroker

    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    conn = open_db(cfg.db_path)
    session_id = getattr(args, "session", None)
    broker = ApprovalBroker(
        conn,
        decider=_cli_approval_decider(out),
        timeout_s=cfg.writes.approval_timeout_s,
    )
    hctx = HelperContext(cfg, conn, session_id=session_id, approval_broker=broker)
    router = ModelRouter(cfg, conn)
    loop = AgentLoop(router, hctx)
    conv = Conversation()
    task = AgentTask(
        action=action_id,
        topic=args.topic,
        profile=args.profile,
        two_phase=True if args.two_phase else None,
        session_id=session_id,
    )
    try:
        res = loop.ask(conv, " ".join(question_parts), task=task)
        print(res.text, file=out)
        if res.write_report is not None and not res.write_report.is_empty:
            print("\n" + res.write_report.format_markdown(), file=out)
        return 0
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


def cmd_actions_run(args: argparse.Namespace, out=None) -> int:
    out = out or sys.stdout
    return _run_agent_action(args, args.action_id, args.prompt, out)


def cmd_ask(args: argparse.Namespace, out=None) -> int:
    out = out or sys.stdout
    return _run_agent_action(args, args.action, args.question, out)


def cmd_chat(args: argparse.Namespace, out=None, inp=None) -> int:
    from brain.actions import ActionError
    from brain.models import ModelRouter
    from brain.sessions import SessionManager
    from brain.writes import ApprovalBroker

    out = out or sys.stdout
    inp = inp or sys.stdin
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    conn = open_db(cfg.db_path)
    broker = ApprovalBroker(
        conn,
        decider=_cli_approval_decider(out),
        timeout_s=cfg.writes.approval_timeout_s,
    )
    router = ModelRouter(cfg, conn)
    mgr = SessionManager(cfg, conn, router, approval_broker=broker)
    try:
        sess, conv = mgr.start_session(
            topic=args.topic,
            action=args.action,
            profile=args.profile,
        )
    except (ValueError, ActionError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    print(
        f"Started session #{sess.id} (action={sess.action}, topic={sess.topic or 'global'}). "
        "Type '/end' or Ctrl-D to finish and generate summary.",
        file=out,
    )
    while True:
        try:
            if inp.isatty():
                print("> ", end="", flush=True, file=out)
            line = inp.readline()
        except KeyboardInterrupt:
            print("", file=out)
            break
        if not line:
            break
        msg = line.strip()
        if not msg:
            continue
        if msg.lower() in ("/end", "/quit", "/exit"):
            break
        try:
            res, conv = mgr.send_message(
                sess.id,
                msg,
                conv=conv,
                two_phase=True if args.two_phase else None,
            )
            print(res.text, file=out)
        except Exception as e:
            print(f"ERROR: {e}", file=sys.stderr)

    rep = mgr.end_session(sess.id, reason="explicit")
    print("\n" + rep.format_markdown(), file=out)
    return 0


def cmd_sessions_list(args: argparse.Namespace, out=None) -> int:
    from brain.sessions import list_sessions

    out = out or sys.stdout
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    conn = open_db(cfg.db_path)
    sessions = list_sessions(conn, limit=args.limit, active_only=args.active)
    if not sessions:
        print("No sessions found.", file=out)
        return 0
    for s in sessions:
        state = "active" if s.is_active else f"ended:{s.end_reason}"
        print(
            f"#{s.id:<4} [{state:14}] action={s.action:<8} topic={s.topic or '(global)':<22} "
            f"summary={s.summary_status} updated={s.updated_at or s.created_at}",
            file=out,
        )
    return 0


def cmd_sessions_show(args: argparse.Namespace, out=None) -> int:
    from brain.sessions import get_session_detail

    out = out or sys.stdout
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    conn = open_db(cfg.db_path)
    det = get_session_detail(conn, args.session_id)
    if det is None:
        print(f"ERROR: session {args.session_id} not found", file=sys.stderr)
        return 2
    s = det.session
    print(f"id            : {s.id}", file=out)
    print(f"action        : {s.action}", file=out)
    print(f"topic         : {s.topic or '(global)'}", file=out)
    print(f"model_override: {s.model_overrides or '{}'}", file=out)
    print(f"created_at    : {s.created_at}", file=out)
    print(f"updated_at    : {s.updated_at}", file=out)
    print(f"ended_at      : {s.ended_at or '(active)'}", file=out)
    print(f"summary_status: {s.summary_status} ({s.summary_path or '-'})", file=out)
    print(f"messages      : {len(det.messages)}", file=out)
    print(f"executed_code : {len(det.executed_code)}", file=out)
    print(f"created_files : {len(det.created_files)}", file=out)
    cost = f"${det.total_cost_usd:.5f}" if det.total_cost_usd is not None else "n/a"
    print(f"tokens        : {det.tokens_in} in + {det.tokens_out} out (cost {cost})", file=out)
    return 0


def cmd_sessions_end(args: argparse.Namespace, out=None) -> int:
    from brain.models import ModelRouter
    from brain.sessions import SessionManager

    out = out or sys.stdout
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    conn = open_db(cfg.db_path)
    mgr = SessionManager(cfg, conn, ModelRouter(cfg, conn))
    try:
        rep = mgr.end_session(args.session_id, reason="explicit")
    except KeyError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(rep.format_markdown(), file=out)
    return 0


def cmd_sessions_expire(args: argparse.Namespace, out=None) -> int:
    from brain.models import ModelRouter
    from brain.sessions import SessionManager

    out = out or sys.stdout
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    conn = open_db(cfg.db_path)
    mgr = SessionManager(cfg, conn, ModelRouter(cfg, conn))
    reports = mgr.expire_inactive_sessions(timeout_s=args.timeout)
    print(f"Expired {len(reports)} inactive session(s).", file=out)
    for rep in reports:
        print(rep.format_markdown(), file=out)
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    from brain.web import serve

    try:
        serve(
            args.config,
            host=args.host,
            port=args.port,
            allow_remote=args.allow_remote,
        )
        return 0
    except (ConfigError, PermissionError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


def cmd_eval(args: argparse.Namespace, out=None) -> int:
    from brain.eval import format_eval_report, run_eval

    out = out or sys.stdout
    bpath = Path(args.benchmark) if args.benchmark else None
    try:
        report = run_eval(bpath)
    except (OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report.to_dict(), indent=2), file=out)
    else:
        print(format_eval_report(report), file=out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="brain")
    ap.add_argument("--config", "-c", help="path to brain.config.yaml")
    ap.add_argument("--debug", action="store_true", help="enable verbose debug logs including scrubbed prompts")
    ap.add_argument("--json-logs", action="store_true", help="emit structured JSON log records to stderr")
    sub = ap.add_subparsers(dest="cmd", required=True)
    cfg = sub.add_parser("config", help="configuration commands")
    cfg_sub = cfg.add_subparsers(dest="sub", required=True)
    chk = cfg_sub.add_parser("check", help="validate config and show topics tree")
    chk.set_defaults(func=cmd_config_check)

    sc = sub.add_parser("scan", help="incrementally scan the Drive mirror into the index")
    sc.add_argument("--topic", help="limit to a topic, e.g. scuola/machine-learning")
    sc.add_argument("--limit", type=int, default=50, help="max changes to list")
    sc.set_defaults(func=cmd_scan)
    stt = sub.add_parser("status", help="pending new/changed/deleted files per topic")
    stt.add_argument("--depth", type=int, default=2, help="topic depth to aggregate (0 = full)")
    stt.set_defaults(func=cmd_status)
    se = sub.add_parser("search", help="full-text search")
    se.add_argument("query", nargs="+")
    se.add_argument("--topic"); se.add_argument("--source"); se.add_argument("--kind")
    se.add_argument("--limit", type=int, default=10)
    se.set_defaults(func=cmd_search)
    hp = sub.add_parser("helpers", help="print the compact helper reference for the system prompt")
    hp.add_argument("--writes", action="store_true", help="include (unimplemented) write helpers")
    hp.set_defaults(func=cmd_helpers)
    rn = sub.add_parser("run", help="run a Python snippet in the sandbox")
    rn.add_argument("code", nargs="?")
    rn.add_argument("--file", "-f", help="read code from file ('-' = stdin)")
    rn.add_argument("--docker", action="store_true", help="use DockerSandbox")
    rn.set_defaults(func=cmd_run)
    ask_p = sub.add_parser("ask", help="ask a question to Brain")
    ask_p.add_argument("question", nargs="+", help="the user question")
    ask_p.add_argument("--action", default="ask", help="action id to run (default: ask)")
    ask_p.add_argument("--topic", help="topic context, e.g. scuola/machine-learning")
    ask_p.add_argument("--profile", help="override model profile")
    ask_p.add_argument("--two-phase", action="store_true", help="enable two-phase retriever/reasoner gathering")
    ask_p.add_argument("--session", type=int, help="optional session id")
    ask_p.set_defaults(func=cmd_ask)

    chat_p = sub.add_parser("chat", help="start an interactive chat session (end with /end)")
    chat_p.add_argument("--topic", help="optional topic scope, e.g. scuola/machine-learning")
    chat_p.add_argument("--action", default="ask", help="action id (default: ask)")
    chat_p.add_argument("--profile", help="override model profile")
    chat_p.add_argument("--two-phase", action="store_true", help="enable two-phase gathering")
    chat_p.set_defaults(func=cmd_chat)

    sess_p = sub.add_parser("sessions", help="inspect or end chat sessions")
    sess_sub = sess_p.add_subparsers(dest="sub", required=True)
    sess_ls = sess_sub.add_parser("list", help="list sessions")
    sess_ls.add_argument("--active", action="store_true", help="only show active sessions")
    sess_ls.add_argument("--limit", type=int, default=50)
    sess_ls.set_defaults(func=cmd_sessions_list)
    sess_sh = sess_sub.add_parser("show", help="show details for a session")
    sess_sh.add_argument("session_id", type=int)
    sess_sh.set_defaults(func=cmd_sessions_show)
    sess_end = sess_sub.add_parser("end", help="end and summarize a session")
    sess_end.add_argument("session_id", type=int)
    sess_end.set_defaults(func=cmd_sessions_end)
    sess_exp = sess_sub.add_parser("expire", help="end all inactive sessions past timeout")
    sess_exp.add_argument("--timeout", type=float, help="override sessions.inactivity_timeout_s")
    sess_exp.set_defaults(func=cmd_sessions_expire)

    web_p = sub.add_parser("web", help="start the localhost FastAPI Web UI")
    web_p.add_argument("--host", default="127.0.0.1", help="bind host (default: 127.0.0.1)")
    web_p.add_argument("--port", type=int, default=8000, help="bind port (default: 8000)")
    web_p.add_argument("--allow-remote", action="store_true", help="allow non-local bind/requests (disabled by default)")
    web_p.set_defaults(func=cmd_web)

    srv_p = sub.add_parser("serve", help="start the Brain Web UI server (alias for web)")
    srv_p.add_argument("--host", default="127.0.0.1", help="bind host (default: 127.0.0.1)")
    srv_p.add_argument("--port", type=int, default=8000, help="bind port (default: 8000)")
    srv_p.add_argument("--allow-remote", action="store_true", help="allow non-local bind/requests (disabled by default)")
    srv_p.set_defaults(func=cmd_web)

    eval_p = sub.add_parser("eval", help="run the benchmark suite and token-efficiency comparison")
    eval_p.add_argument("--benchmark", help="path to custom benchmark YAML (default: built-in 20-case suite)")
    eval_p.add_argument("--json", action="store_true", help="output machine-readable JSON")
    eval_p.set_defaults(func=cmd_eval)

    act_p = sub.add_parser("actions", help="list, inspect, or run actions")
    act_sub = act_p.add_subparsers(dest="sub", required=True)
    act_ls = act_sub.add_parser("list", help="list available actions")
    act_ls.add_argument("--all", action="store_true", help="include disabled stub actions")
    act_ls.set_defaults(func=cmd_actions_list)
    act_sh = act_sub.add_parser("show", help="show details for an action")
    act_sh.add_argument("action_id")
    act_sh.set_defaults(func=cmd_actions_show)
    act_rn = act_sub.add_parser("run", help="run a named action")
    act_rn.add_argument("action_id")
    act_rn.add_argument("prompt", nargs="+")
    act_rn.add_argument("--topic", help="topic context")
    act_rn.add_argument("--profile", help="override model profile")
    act_rn.add_argument("--two-phase", action="store_true", help="enable two-phase gathering")
    act_rn.add_argument("--session", type=int, help="optional session id")
    act_rn.set_defaults(func=cmd_actions_run)

    ini = sub.add_parser("init", help="full run: scan, OCR (if confirmed), repo summaries, all INDEX.md")
    ini.add_argument("--topic", help="limit to a topic, e.g. scuola/machine-learning")
    ini.add_argument("--yes", "-y", action="store_true", help="confirm OCR without prompting")
    ini.add_argument("--no-ocr", action="store_true", help="skip OCR step")
    ini.add_argument("--force", action="store_true", help="regenerate even if up to date")
    ini.set_defaults(func=cmd_init)

    upd = sub.add_parser("update", help="incremental run: scan, OCR, repos, affected INDEX.md + ancestors")
    upd.add_argument("--topic", help="limit to a topic, e.g. scuola/machine-learning")
    upd.add_argument("--force", action="store_true", help="regenerate even if up to date")
    upd.set_defaults(func=cmd_update)

    idx = sub.add_parser("index", help="regenerate INDEX.md for one folder")
    idx.add_argument("--folder", required=True, help="topic or source/topic folder path")
    idx.add_argument("--detail", choices=["low", "mid", "high"], help="explicit detail level")
    idx.set_defaults(func=cmd_index)

    ocr_p = sub.add_parser("ocr", help="transcribe handwritten PDFs (or dry-run cost estimate)")
    ocr_p.add_argument("--topic", help="limit to a topic")
    ocr_p.add_argument("--dry-run", action="store_true", help="list files, pages, and cost estimate without calling models")
    ocr_p.add_argument("--force", action="store_true", help="re-transcribe even if source hash matches")
    ocr_p.set_defaults(func=cmd_ocr)

    sch = sub.add_parser("schedule", help="daily update scheduler commands")
    sch_sub = sch.add_subparsers(dest="sub", required=True)
    sch_st = sch_sub.add_parser("status", help="show scheduler configuration and next run")
    sch_st.set_defaults(func=cmd_schedule_status)
    sch_run = sch_sub.add_parser("run", help="run the daily scheduler in the foreground")
    sch_run.set_defaults(func=cmd_schedule_run)
    sch_cr = sch_sub.add_parser("cron", help="print a crontab line for OS-level scheduling")
    sch_cr.set_defaults(func=cmd_schedule_cron)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.debug:
        os.environ["BRAIN_DEBUG"] = "1"
    configure_logging(debug=args.debug, json_logs=args.json_logs)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
