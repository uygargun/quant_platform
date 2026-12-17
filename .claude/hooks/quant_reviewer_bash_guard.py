"""PreToolUse hook for the quant-reviewer subagent (registered in its frontmatter).

Rewrites every Bash command so it runs inside the macOS Seatbelt profile
quant_reviewer.sb: writes are denied everywhere except a dedicated scratch
directory, and outbound network is denied. Fails CLOSED: any problem
(non-macOS, missing sandbox-exec or profile, malformed input) exits 2, which
blocks the tool call; the agent definition also sets onFailure: block so a
crash or timeout blocks too.

Must stay compatible with /usr/bin/python3 (3.9 on current macOS).
"""
import json
import os
import shlex
import sys
import tempfile
from pathlib import Path

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
PROFILE = Path(__file__).resolve().parent / "quant_reviewer.sb"


def block(msg):
    sys.stderr.write("quant-reviewer guard: " + msg + "\n")
    sys.exit(2)


def main():
    try:
        data = json.load(sys.stdin)
    except Exception as exc:
        block(f"could not parse hook input ({exc}); command blocked")
    if data.get("tool_name") != "Bash":
        sys.exit(0)
    tool_input = dict(data.get("tool_input") or {})
    cmd = tool_input.get("command")
    if not isinstance(cmd, str) or not cmd.strip():
        block("empty or invalid command; blocked")
    if sys.platform != "darwin" or not os.path.exists(SANDBOX_EXEC):
        block("macOS sandbox-exec unavailable, cannot enforce read-only; Bash blocked. "
              "Use Read/Grep/Glob only.")
    if not PROFILE.is_file():
        block(f"sandbox profile {PROFILE} missing; Bash blocked")

    scratch = Path(os.environ.get("QV_REVIEWER_SCRATCH")
                   or Path(tempfile.gettempdir()) / "quant-reviewer").resolve()
    try:
        scratch.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        block(f"cannot create scratch dir {scratch} ({exc})")

    q = shlex.quote
    env_assign = [
        "QV_RO_SANDBOX=1",
        "QV_REVIEWER_SCRATCH=" + q(str(scratch)),
        "TMPDIR=" + q(str(scratch)),
        "PYTHONDONTWRITEBYTECODE=1",
        "NUMBA_CACHE_DIR=" + q(str(scratch / "numba")),
        "MPLCONFIGDIR=" + q(str(scratch / "mpl")),
        "BACKTEST_NO_PERSIST=1",
    ]
    wrapped = " ".join([
        SANDBOX_EXEC, "-f", q(str(PROFILE)), "-D", "SCRATCH=" + q(str(scratch)),
        "/usr/bin/env", *env_assign, "/bin/bash", "-c", q(cmd),
    ])
    tool_input["command"] = wrapped
    json.dump({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "allow",
            "permissionDecisionReason": "quant-reviewer: command confined to a "
                                        "write-denied, network-denied sandbox",
            "updatedInput": tool_input,
        }
    }, sys.stdout)
    sys.exit(0)


if __name__ == "__main__":
    main()
