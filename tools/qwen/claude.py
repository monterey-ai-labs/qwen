"""Run a tool-free Claude Max review. Store only aggregate counts in usage.json."""

import json
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parents[2] / ".local/qwen"
TRACK = HERE / "usage.json"
FIELDS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def now():
    return round(time.time() * 1000)


env = {
    k: v
    for k, v in os.environ.items()
    if not k.startswith(("ANTHROPIC_", "CLAUDE_CODE_USE_", "CLAUDE_CODE_OAUTH"))
}
auth = json.loads(subprocess.check_output(["claude", "auth", "status", "--json"], env=env))
if not all(
    [
        auth.get("loggedIn"),
        auth.get("authMethod") == "claude.ai",
        auth.get("subscriptionType") == "max",
        auth.get("apiProvider") == "firstParty",
    ]
):
    raise SystemExit("Claude Max subscription not active")
phase = sys.argv[1]
prompt = sys.stdin.read()
runs = json.loads(TRACK.read_text())["runs"] if TRACK.is_file() else []
run = dict(at=now(), phase=phase, running=True, model=None, effort="high", tokens=0)
runs.append(run)
messages = {}


def save():
    run.update({k: sum(v.get(k, 0) or 0 for v in messages.values()) for k in FIELDS})
    run.update(tokens=sum(run[k] for k in FIELDS), messages=len(messages))
    report = dict(
        at=now(),
        tokens=sum(r["tokens"] for r in runs),
        model=run["model"],
        phase=phase,
        running=run["running"],
        runs=runs,
    )
    for k in FIELDS:
        report[k] = sum(r.get(k, 0) for r in runs)
    temp = TRACK.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2))
    temp.replace(TRACK)


def update(id, usage):
    if not id or not usage:
        return
    values = messages.setdefault(id, {})
    for key in FIELDS:
        if isinstance(usage.get(key), int):
            values[key] = max(values.get(key, 0), usage[key])
    save()


save()
child = subprocess.Popen(
    [
        "claude",
        "-p",
        "--tools",
        "",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--model",
        "claude-opus-5-5",
        "--effort",
        run["effort"],
    ],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    env=env,
    cwd=HERE,
    text=True,
)
child.stdin.write(prompt)
child.stdin.close()
current = None
try:
    for line in child.stdout:
        event = json.loads(line)
        kind = event.get("type")
        if kind == "stream_event":
            part = event.get("event", {})
            if part.get("type") == "message_start":
                msg = part["message"]
                current = msg.get("id")
                run["model"] = msg.get("model")
                update(current, msg.get("usage"))
            elif part.get("type") == "message_delta":
                update(current, part.get("usage"))
        elif kind == "assistant":
            msg = event["message"]
            current = msg.get("id")
            run["model"] = msg.get("model")
            update(current, msg.get("usage"))
        elif kind == "result":
            run["ok"] = not event.get("is_error")
            run["reported_tokens"] = sum(event.get("usage", {}).get(k, 0) or 0 for k in FIELDS)
            print(event.get("result", ""))
    status = child.wait()
finally:
    if child.poll() is None:
        child.terminate()
    run.update(running=False, end=now())
    save()
sys.exit(status or int(not run.get("ok", False)))
