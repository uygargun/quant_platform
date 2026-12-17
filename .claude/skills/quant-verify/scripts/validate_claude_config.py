"""Independent validator for this repo's .claude/ skills, agents and hooks.

Why: `claude plugin validate` passed a SKILL.md with invalid YAML and a
misspelled key (2026-12-17), and Claude Code silently ignores unknown
frontmatter keys — so a typo like `disable-model-invocaton` would quietly make
a manual-only skill auto-invocable. This script fails loudly instead.

Checks
  skills  (.claude/skills/*/SKILL.md) and agents (.claude/agents/*.md):
    - frontmatter present, valid YAML, a mapping
    - only documented keys (typos reported with a suggestion)
    - required/typed fields; description(+when_to_use) <= 1536 chars
    - skill name matches its directory
  agents: preloaded `skills` exist and are not disable-model-invocation
  hooks:  referenced command files and sandbox profiles exist; onFailure valid;
          hook scripts compile under /usr/bin/python3 (the interpreter hooks use)
  all .md under .claude: relative links resolve; ${CLAUDE_SKILL_DIR}/... paths exist
  policy: no bare `pytest` / `python -m pytest` in fenced code blocks of skills or
          agents (tests must go through safe_pytest.py)
  scripts: every .py under .claude compiles

Usage:  python .claude/skills/quant-verify/scripts/validate_claude_config.py [--root DIR]
        python .claude/skills/quant-verify/scripts/validate_claude_config.py --self-test
Exit 0 = valid, 1 = problems found. Read-only (self-test writes only to a temp dir).
Key lists reflect code.claude.com/docs (skills, sub-agents) as of 2026-12-17;
update them when the docs add fields.
"""
from __future__ import annotations

import argparse
import difflib
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

SKILL_KEYS = {
    "name", "description", "when_to_use", "argument-hint", "arguments",
    "disable-model-invocation", "user-invocable", "allowed-tools", "disallowed-tools",
    "model", "effort", "context", "agent", "background", "hooks", "paths", "shell",
    "metadata", "license", "compatibility",
}
AGENT_KEYS = {
    "name", "description", "tools", "disallowedTools", "model", "permissionMode",
    "maxTurns", "autoCompactWindow", "skills", "mcpServers", "hooks", "memory",
    "background", "omitClaudeMd", "effort", "isolation", "color", "initialPrompt",
    "experimental",
}
SKILL_BOOL = {"disable-model-invocation", "user-invocable", "background"}
AGENT_BOOL = {"omitClaudeMd", "background"}
DESC_CAP = 1536
LINK_RE = re.compile(r"\]\(([^)\s#]+)(?:#[^)]*)?\)")
SKILLDIR_RE = re.compile(r"\$\{CLAUDE_SKILL_DIR\}/([\w./-]+)")
PROJDIR_RE = re.compile(r"\$CLAUDE_PROJECT_DIR/([\w./-]+)|\$\{CLAUDE_PROJECT_DIR\}/([\w./-]+)")
BARE_PYTEST_RE = re.compile(r"(^|[\s;&|(])(python\d?(\.\d+)? -m pytest|pytest)(\s|$)")


class Report:
    def __init__(self):
        self.problems: list[str] = []
        self.checked = 0

    def bad(self, where, msg):
        self.problems.append(f"{where}: {msg}")


def parse_frontmatter(path: Path, rep: Report):
    text = path.read_text()
    if not text.startswith("---\n"):
        rep.bad(path, "no frontmatter (file must start with '---' on line 1)")
        return None, text
    parts = text.split("---\n", 2)
    if len(parts) < 3:
        rep.bad(path, "unterminated frontmatter")
        return None, text
    try:
        fm = yaml.safe_load(parts[1])
    except yaml.YAMLError as exc:
        rep.bad(path, f"invalid YAML frontmatter (Claude Code would load it with NO fields): "
                      f"{str(exc).splitlines()[0]}")
        return None, parts[2]
    if not isinstance(fm, dict):
        rep.bad(path, "frontmatter is not a mapping")
        return None, parts[2]
    return fm, parts[2]


def check_keys(path, fm, allowed, bools, rep):
    for k, v in fm.items():
        if k not in allowed:
            hint = difflib.get_close_matches(k, allowed, n=1)
            rep.bad(path, f"unknown key '{k}' (silently ignored by Claude Code)"
                          + (f" — did you mean '{hint[0]}'?" if hint else ""))
        elif k in bools and not isinstance(v, bool):
            rep.bad(path, f"'{k}' should be a boolean, got {v!r}")
    desc = fm.get("description")
    if not isinstance(desc, str) or not desc.strip():
        rep.bad(path, "missing or empty 'description'")
    else:
        total = len((desc + " " + str(fm.get("when_to_use", ""))).strip())
        if total > DESC_CAP:
            rep.bad(path, f"description+when_to_use is {total} chars (> {DESC_CAP}, truncated)")


def check_hooks(path, fm, root, rep):
    hooks = fm.get("hooks")
    if hooks is None:
        return
    if not isinstance(hooks, dict):
        rep.bad(path, "'hooks' must be a mapping of event -> matcher groups")
        return
    for event, groups in hooks.items():
        for g in groups or []:
            for h in (g or {}).get("hooks", []):
                if h.get("type") != "command":
                    continue
                if h.get("onFailure") not in (None, "block", "allow", "continue"):
                    rep.bad(path, f"hook onFailure={h.get('onFailure')!r} not recognised")
                for m in PROJDIR_RE.finditer(h.get("command", "")):
                    rel = m.group(1) or m.group(2)
                    target = root / rel
                    if not target.exists():
                        rep.bad(path, f"hook command references missing file {rel}")
                    elif target.suffix == ".py":
                        r = subprocess.run(["/usr/bin/python3", "-c",
                                            "import ast,sys; ast.parse(open(sys.argv[1]).read())",
                                            str(target)], capture_output=True, text=True)
                        if r.returncode != 0:
                            rep.bad(path, f"hook script {rel} does not parse under "
                                          f"/usr/bin/python3: {r.stderr.strip()[-200:]}")


def check_body(path: Path, body: str, rep: Report, skill_dir: Path | None):
    for link in LINK_RE.findall(body):
        if "://" in link or link.startswith("mailto:"):
            continue
        if not (path.parent / link).resolve().exists():
            rep.bad(path, f"broken relative link -> {link}")
    if skill_dir is not None:
        for rel in SKILLDIR_RE.findall(body):
            rel = rel.rstrip(".")
            if not (skill_dir / rel).exists():
                rep.bad(path, f"${{CLAUDE_SKILL_DIR}}/{rel} does not exist")


def check_bare_pytest(path: Path, text: str, rep: Report):
    in_code = False
    for i, line in enumerate(text.splitlines(), 1):
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code and "safe_pytest" not in line and BARE_PYTEST_RE.search(line):
            rep.bad(f"{path}:{i}", f"bare pytest in a code block (use safe_pytest.py): "
                                   f"{line.strip()[:80]}")


def validate(root: Path) -> Report:
    rep = Report()
    claude = root / ".claude"
    skills_meta: dict[str, dict] = {}
    for sk in sorted((claude / "skills").glob("*/SKILL.md")):
        rep.checked += 1
        fm, body = parse_frontmatter(sk, rep)
        check_body(sk, body, rep, sk.parent)
        check_bare_pytest(sk, body, rep)
        if fm is None:
            continue
        check_keys(sk, fm, SKILL_KEYS, SKILL_BOOL, rep)
        check_hooks(sk, fm, root, rep)
        name = fm.get("name", sk.parent.name)
        if name != sk.parent.name:
            rep.bad(sk, f"name '{name}' differs from directory '{sk.parent.name}'")
        skills_meta[name] = fm
    for ag in sorted((claude / "agents").glob("*.md")):
        rep.checked += 1
        fm, body = parse_frontmatter(ag, rep)
        check_body(ag, body, rep, None)
        check_bare_pytest(ag, body, rep)
        if fm is None:
            continue
        check_keys(ag, fm, AGENT_KEYS, AGENT_BOOL, rep)
        check_hooks(ag, fm, root, rep)
        for s in fm.get("skills") or []:
            if s not in skills_meta:
                rep.bad(ag, f"preloads unknown skill '{s}'")
            elif skills_meta[s].get("disable-model-invocation") is True:
                rep.bad(ag, f"preloads '{s}', which has disable-model-invocation: true "
                            "(cannot be preloaded)")
    for md in sorted(claude.rglob("*.md")):
        if md.name != "SKILL.md" and md.parent.name != "agents":
            rep.checked += 1
            check_body(md, md.read_text(), rep, None)
    for py in sorted(claude.rglob("*.py")):
        if "__pycache__" in py.parts:
            continue
        rep.checked += 1
        try:
            py_compile.compile(str(py), cfile=str(Path(tempfile.gettempdir()) / "qv_vcc.pyc"),
                               doraise=True)
        except py_compile.PyCompileError as exc:
            rep.bad(py, f"does not compile: {exc.msg.strip()[-200:]}")
    return rep


def self_test() -> int:
    """Each broken fixture must be detected; the clean fixture must pass."""
    good_skill = "---\nname: s\ndescription: ok\n---\nbody [r](ref.md)\n"
    fm = "---\nname: s\ndescription: ok\n"
    cases = {
        "clean": ({"skills/s/SKILL.md": good_skill, "skills/s/ref.md": "x"}, 0),
        "invalid_yaml": ({"skills/s/SKILL.md":
                          "---\nname: s\ndescription: use when editing these: a, b\n---\nx\n"}, 1),
        "typo_key": ({"skills/s/SKILL.md": fm + "disable-model-invocaton: true\n---\nx\n"}, 1),
        "broken_link": ({"skills/s/SKILL.md": fm + "---\n[a](nope.md)\n"}, 1),
        "bare_pytest": ({"skills/s/SKILL.md": fm + "---\n```bash\npytest -q\n```\n"}, 1),
        "preload_manual": ({"skills/s/SKILL.md": fm + "disable-model-invocation: true\n---\nx\n",
                            "agents/a.md": "---\nname: a\ndescription: ok\n"
                                           "skills:\n  - s\n---\nx\n"}, 1),
        "missing_hook_file": ({"agents/a.md": "---\nname: a\ndescription: ok\nhooks:\n"
                               "  PreToolUse:\n    - matcher: Bash\n      hooks:\n"
                               "        - type: command\n          command: python3 "
                               "\"$CLAUDE_PROJECT_DIR/.claude/hooks/x.py\"\n---\nx\n"}, 1),
        "desc_too_long": ({"skills/s/SKILL.md": "---\nname: s\ndescription: " + "x" * 1600
                           + "\n---\nx\n"}, 1),
    }
    ok = True
    for name, (files, expect_fail) in cases.items():
        tmp = Path(tempfile.mkdtemp(prefix="qv-vcc-"))
        try:
            for rel, content in files.items():
                p = tmp / ".claude" / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content)
            (tmp / ".claude" / "skills").mkdir(parents=True, exist_ok=True)
            (tmp / ".claude" / "agents").mkdir(parents=True, exist_ok=True)
            rep = validate(tmp)
            detected = bool(rep.problems)
            good = detected == bool(expect_fail)
            ok &= good
            print(f"{'ok  ' if good else 'BAD '} self-test {name:<18s} "
                  f"expected {'problem' if expect_fail else 'clean'}, got "
                  f"{rep.problems[0][-90:] if detected else 'clean'}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[4]))
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    rep = validate(Path(a.root))
    for p in rep.problems:
        print("PROBLEM", p)
    print(f"RESULT: {'FAIL' if rep.problems else 'PASS'} — {rep.checked} files checked, "
          f"{len(rep.problems)} problem(s)")
    return 1 if rep.problems else 0


if __name__ == "__main__":
    sys.exit(main())
