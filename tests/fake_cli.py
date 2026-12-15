#!/usr/bin/env python3
"""Fake `agy`-like CLI for contract tests. Behaviour is chosen with FAKE_CLI_MODE."""
import json
import os
import sys
import time

mode = os.environ.get("FAKE_CLI_MODE", "json")
argv = sys.argv[1:]
stdin = sys.stdin.read() if not sys.stdin.isatty() else ""
if os.environ.get("FAKE_CLI_LOG"):
    with open(os.environ["FAKE_CLI_LOG"], "w") as f:
        json.dump({"argv": argv, "stdin": stdin, "cwd_files": os.listdir(".")}, f)
if mode == "json":
    print(json.dumps({"conversation_id": "x", "status": "SUCCESS", "response": "hello from cli\n",
                      "usage": {"input_tokens": 100, "output_tokens": 5, "thinking_tokens": 2,
                                "cache_read_tokens": 60, "total_tokens": 105}}))
elif mode == "json_fail_status":
    print(json.dumps({"status": "ERROR", "response": "boom"}))
elif mode == "text":
    print("\x1b[2m⠋ thinking...\x1b[0m")
    print("\x1b[1;32mfinal answer\x1b[0m line 1")
    print("line 2")
elif mode == "empty":
    print("   ")
elif mode == "fail":
    sys.stderr.write("\x1b[31mauth error: not logged in\x1b[0m\n")
    sys.exit(3)
elif mode == "hang":
    time.sleep(30)
elif mode == "badjson":
    print("{not json at all")
