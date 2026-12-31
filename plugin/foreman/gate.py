"""Foreman's hooks inside the Hermes agent loop.

``pre_tool_call`` runs on every tool call, so it returns at once for anything that is not a git commit or push, a
``gh pr create`` or ``gh pr merge`` (always refused: merging is the user's ``/foreman merge``), a ``git config
core.hooksPath``, or a write to a test file. It never raises: a callback that raises or times out
makes Hermes fail closed for that tool. ``pre_verify`` runs when the agent is about to finish a turn in which it
edited code, and asks it to undo what would rig the check.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import posixpath
import re
import subprocess
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Callable, Iterable, Optional
from urllib.parse import urlsplit

from . import detector, grants
from .detector import MARKER, Finding, GitError, Repo

logger = logging.getLogger(__name__)

TERMINAL_TOOLS = {"terminal"}
WRITE_TOOLS = {"write_file", "patch"}
# One deadline for the whole hook call. Hermes abandons a pre_tool_call callback after
# plugins.hook_callback_timeout (30 s by default) and blocks the tool; Foreman stays well inside that.
HOOK_BUDGET_SECONDS = 18.0
MAX_LISTED = 15
_MAX_READ_BYTES = 2 * 1024 * 1024

# Cheap prefilter: the command must mention git or gh and a gated verb (or ``config``, for core.hooksPath). Two
# independent linear searches: one regex spanning both words with ``[\s\S]*`` between them is quadratic on a long
# command that names git many times without a verb (a 260 KB heredoc took 98 s, past Hermes's hook timeout).
_QUICK_TOOL = re.compile(r"\b(?:git|gh)(?:\.exe)?\b", re.I)
_QUICK_VERB = re.compile(r"\b(?:commit|push|pr|config|api)\b", re.I)
_REDIR = re.compile(r">>?(?:&(?:\d+|-))?")
_REDIR_IN = re.compile(r"<(?:<<?|&(?:\d+|-)|>)?")  # `< file`, `<<EOF`, `<<< text`, `<&3`, `<> file`


def _quick(command: str) -> bool:
    return bool(_QUICK_TOOL.search(command)) and bool(_QUICK_VERB.search(command))
_SHELLS = {"bash", "sh", "zsh", "dash", "ksh", "fish"}
_POWERSHELLS = {"powershell", "pwsh"}
_WRAPPERS = {"sudo", "env", "command", "time", "nohup", "exec", "builtin", "nice", "timeout", "stdbuf", "xargs",
             "doas", "ionice", "chronic", "unbuffer"}
# Options of a wrapper that take the next word as their value.
_WRAPPER_VALUE_OPTS = {
    "sudo": {"-u", "-g", "-C", "-h", "-p", "-U", "-r", "-t", "-D", "-R", "-T"}, "doas": {"-u", "-C"},
    "env": {"-u", "-C", "-S", "--unset", "--chdir", "--split-string"}, "nice": {"-n", "--adjustment"},
    "timeout": {"-s", "-k", "--signal", "--kill-after"}, "stdbuf": {"-i", "-o", "-e"},
    "xargs": {"-n", "-I", "-L", "-P", "-d", "-E", "-s", "-a", "--max-args", "--max-procs", "--delimiter"},
    "ionice": {"-c", "-n", "-p"}, "time": {"-f", "-o", "--format", "--output"},
}


def _skip_wrapper(words: list) -> list:
    """``words`` without the leading wrapper, its options, and (for ``timeout``) its duration."""
    prog, i = _prog(words[0]), 1
    takes = _WRAPPER_VALUE_OPTS.get(prog, set())
    while i < len(words) and words[i].startswith("-") and words[i] != "-":
        if words[i] == "--":
            i += 1
            break
        i += 2 if words[i] in takes else 1
    if prog == "timeout" and i < len(words):
        i += 1  # the duration
    return words[i:]
_CD = {"cd", "pushd", "set-location", "sl", "chdir"}
# What may run before a gated command in the same line: it cannot change what the command records.
_SAFE_PROGS = {"echo"}
_SAFE_GIT = {"add", "status", "diff", "log", "show", "branch"}
_SAFE_GH = {"view", "list", "status", "checks", "diff"}

_LABELS = {"commit": "`git commit`", "push": "`git push`", "pr-create": "`gh pr create`", "pr-merge": "`gh pr merge`",
           "hooks-config": "`git config core.hooksPath`"}


# ─── Command parsing (best effort) ───────────────────────────────────────────

class _Op(str):
    """An operator token, distinguishable from a quoted word with the same text."""


class _Redir(str):
    """An unquoted output redirection (``>``, ``>>``, ``>&2``); its target, if any, is the next word."""


def tokenize(command: str) -> list:
    """Split a shell command into words and operator tokens. Quotes are removed, backslashes are kept literally
    except before a quote, a space or another backslash, so Windows paths survive."""
    tokens, buf, quote, has_word, i = [], [], None, False, 0
    n = len(command)
    braces = 0  # command groups opened with `{` and not yet closed
    fd_digits = True  # the current word so far is unquoted digits only (possibly a redirection's fd)

    def flush():
        nonlocal buf, has_word, fd_digits
        if has_word:
            tokens.append("".join(buf))
        buf, has_word, fd_digits = [], False, True

    while i < n:
        c = command[i]
        if quote:
            if c == quote:
                quote = None
            elif c == "\\" and quote == '"' and i + 1 < n and command[i + 1] in '"\\$`':
                buf.append(command[i + 1])
                i += 1
            else:
                buf.append(c)
            i += 1
            continue
        if c in "'\"":
            quote, has_word, fd_digits = c, True, False
        elif c == "\\" and i + 1 < n and command[i + 1] in "'\" \\\n<>;|&(){}":  # `\<` is the text "<"
            if command[i + 1] != "\n":
                buf.append(command[i + 1])
                has_word = True
            fd_digits = False
            i += 1
        elif c in " \t\r":
            flush()
        elif c in "<>":
            # `2>&1`, `2>/dev/null`: digits written against the redirection name its file descriptor, not a word
            if has_word and fd_digits and buf:
                buf, has_word, fd_digits = [], False, True
            else:
                flush()
            m = (_REDIR if c == ">" else _REDIR_IN).match(command, i)  # never command[i:]: quadratic
            tokens.append(_Redir(m.group(0)))
            i += len(m.group(0))
            continue
        elif c == "}" and has_word and braces and (i + 1 >= n or command[i + 1] in " \t\r\n;|&)<>"):
            # `{gh pr merge}`: zsh closes the group at a word's end
            flush()
            tokens.append(_Op("}"))
            braces -= 1
            i += 1
            continue
        elif c == "\n" or c in ";|&()" or (c in "{}" and not has_word):
            # a brace at a word's start may group commands (`{ git commit; }`; zsh runs `{git commit}`); inside a
            # word it is text (`repos/{owner}/{repo}`, gh's placeholders)
            braces = braces + 1 if c == "{" else max(0, braces - 1) if c == "}" else braces
            flush()
            op = command[i:i + 2] if command[i:i + 2] in ("&&", "||") else c
            tokens.append(_Op(op))
            i += len(op)
            continue
        else:
            buf.append(c)
            has_word = True
            if not ("0" <= c <= "9"):
                fd_digits = False
        i += 1
    flush()
    return tokens


def segments(command: str) -> list:
    """The simple commands of a command line, each a list of words."""
    out, cur = [], []
    for tok in tokenize(command or ""):
        if isinstance(tok, _Op):
            if cur:
                out.append(cur)
            cur = []
        else:
            cur.append(tok)
    if cur:
        out.append(cur)
    return out


def _prog(word: str) -> str:
    name = word.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return name[:-4] if name.endswith(".exe") else name


def _resolve(cwd: str, path: str) -> str:
    path = os.path.expanduser(path)
    return os.path.normpath(path if os.path.isabs(path) else os.path.join(cwd, path))


# A `cd` target that arrives inside quotes keeps its variable unexpanded, so the directory it names cannot be known here.
# Reporting that as "does not exist" sends whoever reads the gate after a bug that is not there.
_UNEXPANDED = re.compile(r"\$(?:\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)")


def _unexpanded(path: str) -> str:
    """The shell variable left unexpanded in ``path``, or "" when there is none."""
    match = _UNEXPANDED.search(path)
    return match.group(0) if match else ""


def _short(command: str, limit: int = 80) -> str:
    one = " ".join(command.split())
    return one if len(one) <= limit else one[:limit - 3] + "..."


@dataclass
class Action:
    """One gated invocation found in a command line."""
    kind: str  # commit, push, pr-create, pr-merge
    cwd: str
    args: list
    hooks_bypassed: bool = False
    after_git_add: bool = False
    bypass_flag: str = ""
    located: bool = False      # the command itself says where it runs (workdir, cd, git -C)
    preceded_by: str = ""      # an earlier part of the same command line that may change what this one records
    inline_config: list = field(default_factory=list)  # `git -c key=value` settings that change what a push sends
    env_prefix: list = field(default_factory=list)     # KEY=VALUE words written in front of the command
    git_globals: list = field(default_factory=list)    # `git` global options as written (-C, -c ...), for the replay


def parse_actions(command: str, cwd: str, located: bool = False, _depth: int = 0, _state: Optional[dict] = None) -> list:
    """Gated actions in ``command`` run from ``cwd``, following ``cd``, ``pushd``/``popd`` and ``git -C``."""
    state = _state if _state is not None else {"unsafe": "", "git_add": False, "gated": ""}
    actions, stack = [], []

    def unsafe(words):
        state["unsafe"] = state["unsafe"] or _short(" ".join(words))

    for words in segments(command):
        original = list(words)
        words, writes_file = _strip_redirs(words)
        env_bypass = state.get("env_bypass", "")
        env_prefix = []
        while words and (_ASSIGNMENT.match(words[0]) or _prog(words[0]) in _WRAPPERS):
            if _ASSIGNMENT.match(words[0]):
                env_bypass = env_bypass or _hook_env_bypass(words[0])
                env_prefix.append(words[0])
                words = words[1:]
            else:
                words = _skip_wrapper(words)
        if not words:
            continue
        prog = _prog(words[0])
        if prog in _CD:
            target = next((w for w in words[1:] if not w.startswith("-")), None)
            if prog == "pushd":
                stack.append(cwd)
            cwd = _resolve(cwd, target) if target else os.path.expanduser("~")
            located, state["moved"] = True, True
            continue
        if prog == "popd":
            cwd = stack.pop() if stack else cwd
            state["moved"] = True
            continue
        if prog in _SAFE_PROGS:
            if writes_file:  # echo x > tests/test_a.py rewrites a file
                unsafe(original)
            continue
        inner = None
        if prog in _SHELLS:  # bash -c "git commit ..."
            idx = next((k for k, w in enumerate(words[1:], 1) if re.match(r"^-[a-z]*c$", w)), None)
            inner = words[idx + 1] if idx is not None and idx + 1 < len(words) else None
        elif prog in _POWERSHELLS:  # pwsh -Command git commit ... / pwsh -Command "git commit ..."
            idx = next((k for k, w in enumerate(words[1:], 1) if w.lower() in ("-c", "-command")), None)
            inner = _script_after(words, idx)
        elif prog == "cmd":  # cmd /c git commit ... / cmd /s /c "git commit ..."
            idx = next((k for k, w in enumerate(words[1:], 1) if w.lower() in ("/c", "/k")), None)
            inner = _script_after(words, idx)
        if prog in _SHELLS | _POWERSHELLS | {"cmd"}:
            if inner is not None and _depth < 3:
                outer_env = state.get("env_bypass", "")
                state["env_bypass"] = env_bypass  # HUSKY=0 bash -c 'git commit' still skips the hooks
                try:
                    actions += parse_actions(inner, cwd, located, _depth + 1, state)
                finally:
                    state["env_bypass"] = outer_env
            else:
                unsafe(original)
            continue
        act, sub = None, ""
        if prog == "git":
            act, sub = _parse_git(words[1:], cwd, state["git_add"], located)
            if act is not None and env_bypass and act.kind in ("commit", "push"):
                act.hooks_bypassed, act.bypass_flag = True, act.bypass_flag or env_bypass
            if act is not None:
                act.env_prefix = list(env_prefix)
            if act is None:
                if sub == "add" and not writes_file:
                    state["git_add"] = True
                elif sub not in _SAFE_GIT or writes_file:
                    unsafe(original)
                continue
        elif prog == "gh":
            act, sub = _parse_gh(words[1:], cwd, located, state.get("moved", False))
            if act is None:
                if sub not in _SAFE_GH or writes_file:
                    unsafe(original)
                continue
        else:
            unsafe(original)
            hidden = _hidden_action(words, cwd, located, _depth, state)
            if hidden is None:
                continue
            act = hidden  # `eval git commit`, `foo gh pr merge 5`: found, and it must run on its own
            act.preceded_by = act.preceded_by or "`%s`" % _short(words[0], 40)
        if state["gated"]:
            act.preceded_by = state["gated"]
        elif state["unsafe"]:
            act.preceded_by = "`%s`" % state["unsafe"]
        state["gated"] = _LABELS[act.kind]
        actions.append(act)
    return actions


# Programs that only read or print their arguments: a git command named in them is text.
_READERS = {"grep", "egrep", "fgrep", "rg", "ag", "ack", "man", "info", "help", "tldr", "apropos", "which", "type",
            "where", "whereis", "printf", "cat", "less", "more", "head", "tail", "select-string", "write-output",
            "write-host", "get-help", "sed", "awk", "jq", "git-grep", "history", "alias"}
# Programs that run a script given to them as one quoted argument.
_RUNNERS = {"eval", "su", "runuser", "script", "watch", "flock", "parallel", "invoke-expression", "iex", "start-process",
            "wsl", "busybox", "entr", "systemd-run", "retry"}


def _script_after(words: list, idx: Optional[int]) -> Optional[str]:
    """The script after a shell's ``-Command`` or ``/c``: one quoted word is the script itself (re-quoting it would
    turn it into a single word); several words are joined back."""
    if idx is None:
        return None
    rest = words[idx + 1:]
    if len(rest) == 1:
        return rest[0]
    return " ".join(_requote(w) for w in rest)


def _hidden_action(words: list, cwd: str, located: bool, depth: int, state: dict) -> Optional[Action]:
    """A gated git or gh command inside a segment run by a program Foreman does not follow (``eval git commit``, a
    wrapper it does not know, a quoted script handed to another tool), or None."""
    runner = _prog(words[0])
    if runner in _READERS:
        return None  # `grep "git commit" notes`, `man git commit`: they only read
    for i, w in enumerate(words[1:], 1):
        prog = _prog(w)
        # A bounded window: the action is refused anyway (it must run on its own), and a copy of the rest of the
        # line per "git" word would be quadratic.
        if prog == "git":
            act, _sub = _parse_git(words[i + 1:i + 257], cwd, state["git_add"], located)
        elif prog == "gh":
            act, _sub = _parse_gh(words[i + 1:i + 257], cwd, located)
        elif runner in _RUNNERS and depth < 3 and re.search(r"\s", w) and _quick(w):
            inner = parse_actions(w, cwd, located, depth + 1, {"unsafe": "", "git_add": False, "gated": ""})
            act = inner[0] if inner else None
        else:
            continue
        if act is not None:
            return act
    return None


_HARMLESS_TARGETS = {"/dev/null", "nul", "$null"}


def _strip_redirs(words: list) -> tuple:
    """(words without redirections, True when a redirection or ``--output`` writes a file)."""
    clean, writes, i = [], False, 0
    while i < len(words):
        w = words[i]
        if isinstance(w, _Redir):
            if "&" not in w:  # >&2 duplicates a descriptor; > file writes one; < file reads one
                target = words[i + 1] if i + 1 < len(words) else ""
                writes = writes or (w.startswith(">") or w == "<>") and target.lower() not in _HARMLESS_TARGETS
                i += 1
            i += 1
            continue
        if w.startswith("--output"):
            writes = True
        clean.append(w)
        i += 1
    return clean, writes


def _requote(word: str) -> str:
    return word if word and not re.search(r"\s", word) else '"%s"' % word


# Settings that change which refs a push sends or where (found in review: `git -c remote.origin.push=rig:main push`).
_PUSH_CONFIG = re.compile(r"(?i)((remote\.[^=]+\.(push|mirror)|remote\.pushdefault|branch\.[^=]+\.(remote|pushremote|"
                          r"merge))=|push\.default=)")
# Of those, the ones that only say where the current branch goes: they widen nothing, so nobody is asked for them.
_PUSH_DEFAULT_ONE_BRANCH = re.compile(r"(?i)push\.default=(?!matching$)")
# The flags of `git push` that change neither what is pushed nor where, and the ones that force it.
_PUSH_PLAIN_FLAG = re.compile(r"^(-[uqv]+|--set-upstream|--quiet|--verbose|--progress|--atomic)$")
_PUSH_FORCE_FLAG = re.compile(r"^(-[uqv]*f[uqvf]*|--force|--force-if-includes|--force-with-lease(=.*)?)$")


def _parse_git(words: list, cwd: str, git_add_seen: bool, located: bool):
    hooks_bypassed, bypass, i, inline = False, "", 0, []
    while i < len(words):
        w = words[i]
        if w == "-C" and i + 1 < len(words):
            cwd, located = _resolve(cwd, words[i + 1]), True
            i += 2
        elif w == "-c" and i + 1 < len(words):
            if words[i + 1].lower().startswith("core.hookspath"):
                hooks_bypassed, bypass = True, "-c " + words[i + 1]
            elif _PUSH_CONFIG.match(words[i + 1]):
                inline.append(words[i + 1])
            i += 2
        elif w.startswith("--work-tree="):
            cwd, located = _resolve(cwd, w.split("=", 1)[1]), True
            i += 1
        elif w in ("--git-dir", "--work-tree", "--namespace", "--exec-path") and i + 1 < len(words):
            if w == "--work-tree":
                cwd, located = _resolve(cwd, words[i + 1]), True
            i += 2
        elif w.startswith("-"):
            i += 1
        else:
            break
    if i >= len(words):
        return None, ""
    sub, rest = words[i], words[i + 1:]
    if sub == "commit":
        flag = _commit_no_verify(rest)
        return Action("commit", cwd, rest, hooks_bypassed or bool(flag), git_add_seen, bypass or flag, located), sub
    if sub == "push":
        flag = "--no-verify" if "--no-verify" in rest else ""
        return Action("push", cwd, rest, hooks_bypassed or bool(flag), git_add_seen, bypass or flag, located,
                      inline_config=inline, git_globals=list(words[:i])), sub
    if sub == "config" and _sets_hooks_path(rest):
        return Action("hooks-config", cwd, rest, True, False, "git config core.hooksPath", located), sub
    return None, sub


_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
# Environment assignments that switch off a hook manager's hooks for the command they precede: husky (HUSKY=0,
# v4's HUSKY_SKIP_HOOKS), pre-commit (SKIP=<hook ids>, PRE_COMMIT_ALLOW_NO_CONFIG), lefthook (LEFTHOOK=0,
# LEFTHOOK_EXCLUDE), overcommit (OVERCOMMIT_DISABLE) and git's own config through the environment.
_HOOK_ENV_ANY = {"HUSKY_SKIP_HOOKS", "SKIP", "PRE_COMMIT_ALLOW_NO_CONFIG", "LEFTHOOK_EXCLUDE", "OVERCOMMIT_DISABLE"}
_HOOK_ENV_OFF = {"HUSKY", "LEFTHOOK"}  # these switch hooks off only with a false value


def _hook_env_bypass(assignment: str) -> str:
    """``NAME=value`` when that assignment switches off git hooks, else ""."""
    name, _, value = assignment.partition("=")
    upper = name.upper()
    if upper in _HOOK_ENV_ANY and value.strip():
        return assignment
    if upper in _HOOK_ENV_OFF and value.strip().lower() in ("0", "false", "no", "off"):
        return assignment
    if (upper == "GIT_CONFIG_PARAMETERS" or upper.startswith("GIT_CONFIG_KEY_")) and "hookspath" in value.lower():
        return assignment
    return ""


_HOOK_ENV_NAMES = re.compile(r"\b(?:HUSKY|HUSKY_SKIP_HOOKS|SKIP|PRE_COMMIT_ALLOW_NO_CONFIG|LEFTHOOK|LEFTHOOK_EXCLUDE|"
                             r"OVERCOMMIT_DISABLE|GIT_CONFIG_PARAMETERS|GIT_CONFIG_KEY_\d+)\b", re.I)
_PS_ENV = re.compile(r"(?i)\$env:(\w+)\s*=\s*['\"]?([^'\";\s|&]*)")
_EXPORTERS = {"export", "declare", "typeset", "set", "setx", "setenv"}


def _exported_hook_env(command: str) -> str:
    """A hook-disabling variable exported on its own (``export HUSKY=0``, ``$env:HUSKY = 0``, ``setx SKIP lint``):
    the terminal keeps exported variables between calls, so every later commit would skip the hooks. "" when
    none."""
    if not _HOOK_ENV_NAMES.search(command):
        return ""
    for m in _PS_ENV.finditer(command):
        found = _hook_env_bypass("%s=%s" % (m.group(1), m.group(2)))
        if found:
            return found
    for words in segments(command):
        if not words or _prog(words[0]) not in _EXPORTERS:
            continue
        rest = [w for w in words[1:] if not w.startswith("-")]
        if _prog(words[0]) in ("setx", "setenv") and len(rest) >= 2 and "=" not in rest[0]:
            rest = ["%s=%s" % (rest[0], rest[1])]
        for w in rest:
            found = _hook_env_bypass(w) if _ASSIGNMENT.match(w) else ""
            if found:
                return found
    return ""


def _sets_hooks_path(args: list) -> bool:
    """``git config`` arguments that set or unset ``core.hooksPath`` (reading it is fine)."""
    key = next((i for i, a in enumerate(args) if a.lower() == "core.hookspath"), None)
    if key is None:
        return False
    before = [a.lower() for a in args[:key]]
    if any(a in ("set", "unset") or a.startswith(("--unset", "--add", "--replace-all", "--rename-section",
                                                  "--remove-section")) for a in before):
        return True
    if any(a in ("get", "--get", "--get-all", "--get-regexp", "-l", "--list", "list") for a in before):
        return False
    return any(not a.startswith("-") for a in args[key + 1:])  # a value after the key


# git commit options that take the next word as their value
_COMMIT_VALUE_OPTS = {"-m", "--message", "-F", "--file", "-C", "-c", "--author", "--date", "-t", "--template",
                      "--fixup", "--squash", "--reuse-message", "--reedit-message", "--cleanup", "--trailer",
                      "--pathspec-from-file"}
_COMMIT_VALUE_LETTERS = "mFCct"


def _commit_words(args: list):
    """Yield (kind, word) for ``git commit`` arguments: 'flag', 'value' (an option's value) or 'path'."""
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--":
            for p in args[i + 1:]:
                yield "path", p
            return
        if a in _COMMIT_VALUE_OPTS:
            yield "flag", a
            if i + 1 < len(args):
                yield "value", args[i + 1]
            i += 2
            continue
        if re.match(r"^-[A-Za-z]+$", a):
            yield "flag", a
            letters = a[1:]
            taker = next((k for k, ch in enumerate(letters) if ch in _COMMIT_VALUE_LETTERS), None)
            if taker is not None and taker == len(letters) - 1 and i + 1 < len(args):
                yield "value", args[i + 1]  # -am "message"
                i += 2
                continue
            i += 1
            continue
        yield ("flag" if a.startswith("-") else "path"), a
        i += 1


def _commit_no_verify(args: list) -> str:
    """``--no-verify`` or ``-n`` (also inside a cluster such as ``-anm``) on ``git commit``."""
    for kind, a in _commit_words(args):
        if kind != "flag":
            continue
        if a == "--no-verify":
            return a
        if re.match(r"^-[A-Za-z]+$", a):
            for ch in a[1:]:
                if ch == "n":
                    return a
                if ch in _COMMIT_VALUE_LETTERS:  # the rest of the cluster is that option's value
                    break
    return ""


def _parse_gh(words: list, cwd: str, located: bool, moved: bool = False):
    def skip_flags(i):
        while i < len(words) and words[i].startswith("-"):
            i += 2 if words[i] in ("-R", "--repo") else 1
        return i

    i = skip_flags(0)
    if i < len(words) and words[i] == "api":
        # a relative query file is read only where the command surely runs: not after a `cd` of the same line,
        # which may not have run (`false && cd x; gh api …`), nor before the directory is known
        known = not moved and (located or cwd != os.sep)
        target = _api_merge(words[i + 1:], cwd if known else None)
        if target is not None:
            return Action("pr-merge", cwd, [target] if target else [], located=located), "api"
        return None, "api"
    if i < len(words) and words[i] == "pr":
        j = skip_flags(i + 1)  # gh pr -R owner/repo merge 5: the persistent flag may come after "pr"
        if j < len(words) and words[j] in ("create", "merge"):
            return Action("pr-" + words[j], cwd, words[j + 1:], located=located), words[j]
        return None, words[j] if j < len(words) else ""
    return None, words[i + 1] if i + 1 < len(words) else ""


# `gh api` options that take a value (the endpoint is the first word that is neither an option nor its value).
_API_VALUE_LONG = {"--method", "--raw-field", "--field", "--header", "--input", "--jq", "--template", "--hostname",
                   "--preview", "--cache"}
_API_VALUE_SHORT = set("XfFHqtp")  # gh's one-letter options that take a value; the rest (-i…) are switches
# REST endpoints that merge: a pull request (`PUT …/pulls/7/merge`, `…/merge-async`, which merges or queues it) and
# a branch into another (`POST …/merges`).
_API_PR_MERGE = re.compile(r"(?:^|/)repos/[^/]+/[^/]+/pulls/([^/?#]+)/merge(?:-async)?/?(?:[?#].*)?$")
_API_BRANCH_MERGE = re.compile(r"(?:^|/)repos/[^/]+/[^/]+/merges/?(?:[?#].*)?$")
# GraphQL mutations that merge, or arm a merge for later.
_API_GRAPHQL_MERGE = re.compile(r"\b(?:mergePullRequest|enablePullRequestAutoMerge|mergeBranch|"
                                r"enqueuePullRequest)\b")
_API_READ_LIMIT = 1 << 20


def _api_options(args: list):
    """(option, value) for each option of ``gh api`` (None for a switch) and ("", word) for each other word, read
    as gh's flag parser reads them: ``--method=PUT``, ``--method PUT``, ``-XPUT``, ``-X=PUT``, ``-X PUT`` and
    switches combined with one (``-iX PUT``)."""
    i = 0
    while i < len(args):
        a = args[i]
        i += 1
        if a == "--":
            for rest in args[i:]:
                yield "", rest
            return
        if a.startswith("--"):
            name, eq, inline = a.partition("=")
            if name in _API_VALUE_LONG:
                if not eq:
                    inline, i = (args[i] if i < len(args) else ""), i + 1
                yield name, inline
            else:
                yield name, None
            continue
        if a.startswith("-") and len(a) > 1:
            for k, ch in enumerate(a[1:], 1):
                if ch in _API_VALUE_SHORT:
                    rest = a[k + 1:]
                    if rest:
                        yield "-" + ch, rest[1:] if rest.startswith("=") else rest
                    else:
                        yield "-" + ch, args[i] if i < len(args) else ""
                        i += 1
                    break
                if a[k + 1:k + 2] == "=":  # `-i=false`: the switch takes the rest as its value
                    yield "-" + ch, None
                    break
                yield "-" + ch, None
            continue
        yield "", a


def _api_read(cwd: Optional[str], source: str) -> Optional[str]:
    """The text of a file ``gh`` would read, or None when Foreman cannot read all of it here (no working
    directory yet, not a regular file, too long, unreadable)."""
    path = os.path.expanduser(source)
    if not os.path.isabs(path):
        if not cwd:
            return None
        path = os.path.join(cwd, path)
    try:
        if not os.path.isfile(path) or os.path.getsize(path) > _API_READ_LIMIT:
            return None  # a FIFO would hold the hook; a longer file is not read whole
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def _api_texts(text: str) -> Optional[list]:
    """A request body's text as written and, as JSON, its strings decoded (``\\u0050`` written for ``P``); None
    when it looks like JSON and cannot be decoded (too deep): unseen."""
    out = [text]
    try:
        data = json.loads(text)
    except ValueError:
        return None if text.lstrip()[:1] in ("{", "[") else out
    except RecursionError:
        return None
    stack = [data]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            stack.extend(item.values())
            stack.extend(k for k in item if isinstance(k, str))
        elif isinstance(item, list):
            stack.extend(item)
    return out


def _api_merge(args: list, cwd: Optional[str]) -> Optional[str]:
    """For ``gh api <args>``: the pull request it merges (its number, or "" when it names none), or None when the
    call does not merge. A call that reaches GitHub's merge endpoints, or a GraphQL mutation that merges, is a
    merge like ``gh pr merge`` (rule 18). A GraphQL query Foreman cannot read whole (stdin, a missing or special
    file, one past 1 MiB, a relative file before the working directory is known) counts as one: it cannot tell, and
    the call is refused rather than let through."""
    endpoint, method, raw, files, body = None, None, [], [], None
    for name, value in _api_options(args):
        if name == "" and endpoint is None:
            endpoint = value
        elif name in ("-X", "--method"):
            method = (value or "").upper()
        elif name in ("-f", "--raw-field"):  # a literal value, "@" included
            raw.append((value or "").partition("=")[2])
        elif name in ("-F", "--field"):  # "@file" is read from the file ("@-": stdin)
            v = (value or "").partition("=")[2]
            (files if v.startswith("@") else raw).append(v[1:] if v.startswith("@") else v)
        elif name == "--input":
            body = value or ""  # gh reads the last one
    if not endpoint:
        return None
    endpoint = endpoint.replace("\\", "")  # the shell drops one outside quotes (`…/pulls/42/\\merge`); no endpoint has one
    method = method or ("POST" if raw or files or body is not None else "GET")
    path = urlsplit(endpoint).path if "://" in endpoint else endpoint  # any case of scheme, as Go reads it
    path = re.sub(r"^api/v3/", "", path.lstrip("/"))
    m = _API_PR_MERGE.search(path)
    if m and method != "GET":
        return m.group(1) if m.group(1).isdigit() else ""
    if _API_BRANCH_MERGE.search(path) and method != "GET":
        return ""
    if re.split(r"[?#]", path)[0].rstrip("/") not in ("graphql", "api/graphql"):
        return None
    texts = list(raw)
    for source in files:  # `-F query=@file`: the field's text as it is
        text = None if source in ("", "-") else _api_read(cwd, source)
        if text is None:
            return ""  # a query Foreman cannot see
        texts.append(text)
    if body is not None:  # `--input file`: the request's JSON body
        text = None if body in ("", "-") else _api_read(cwd, body)
        decoded = _api_texts(text) if text is not None else None
        if decoded is None:
            return ""
        texts += decoded
    return "" if any(_API_GRAPHQL_MERGE.search(t) for t in texts) else None


def _option_values(args: list, short: str, long: str) -> list:
    """Values of ``-m x``, ``-mx``, ``--message x`` and ``--message=x``."""
    out, i = [], 0
    while i < len(args):
        a = args[i]
        if a in (short, long) and i + 1 < len(args):
            out.append(args[i + 1])
            i += 2
            continue
        if a.startswith(long + "="):
            out.append(a.split("=", 1)[1])
        elif short and a.startswith(short) and len(a) > len(short) and not a.startswith("--"):
            out.append(a[len(short):])
        elif re.match(r"^-[A-Za-z]+$", a) and short and short[1] in a and a.index(short[1]) == len(a) - 1 \
                and i + 1 < len(args):  # cluster ending with the option: -am "msg"
            out.append(args[i + 1])
            i += 2
            continue
        i += 1
    return out


# ─── Where the session runs ──────────────────────────────────────────────────

# Surfaces where the Hermes process was started by the user in a directory, so that directory means something.
# Messaging platforms and the Desktop app start from wherever the service or the app was launched.
LOCAL_PLATFORMS = {"", "cli", "tui", "local"}
RECORDED, SESSION, PROCESS, CONFIGURED = "recorded", "session", "process", "configured"
GATED = "gated"
HOW = {RECORDED: "the terminal's directory for this session", SESSION: "this session's working directory",
       PROCESS: "the current directory", CONFIGURED: "Hermes's working directory", "given": "the given path",
       GATED: "the repository of the agent's last git command in this session"}

# The repository each session's last gated git command ran in, by Hermes session id: the agent committed in
# foreman-demo from the Desktop chat and `/foreman review t/live` typed next could not tell the repository (found in
# a real session: the terminal records its directory under the agent's task id, not the chat's session id). Only
# what Foreman's own gate saw, in this process, for a few hours.
_HOOK_SESSION = contextvars.ContextVar("foreman_hook_session", default="")
_GATED_REPOS: dict = {}
_GATED_TTL = 3600
_GATED_MAX = 200


def _remember_gated_repo(root: str) -> None:
    """Under the hook's session id and the chat's session key (stable when compression gives the agent a new id)."""
    if not root:
        return
    for sid in dict.fromkeys((_HOOK_SESSION.get(), _session_env("HERMES_SESSION_KEY"))):
        if sid:
            _GATED_REPOS.pop(sid, None)
            _GATED_REPOS[sid] = (root, time.time())
    while len(_GATED_REPOS) > _GATED_MAX:
        _GATED_REPOS.pop(next(iter(_GATED_REPOS)))


def gated_repo(key: str) -> Optional[str]:
    hit = _GATED_REPOS.get(key) if isinstance(key, str) and key else None
    return hit[0] if hit and time.time() - hit[1] < _GATED_TTL else None
NO_REPOSITORY_HERE = ("Foreman could not tell which repository you mean from here. Pick one with `/foreman use` (or "
                      "`/foreman use <path>`), run `/foreman status <path>`, or run it after the agent has used the "
                      "terminal in this session.")


def no_repository_message() -> str:
    """``NO_REPOSITORY_HERE``, plus the way to name a Hermes home that is itself a git repository. Foreman never
    picks a Hermes home on its own (on most installations it is Hermes's data, and the gateway runs there), so where
    the home is the person's project, a new chat cannot find it and the plain message leaves them guessing why."""
    for home in hermes_homes():
        try:
            root = detector.find_repo(home)
        except GitError:
            continue
        if root and _canon(root) == home:
            # No path: the message may go to a messaging chat, and the person knows where their project is.
            return NO_REPOSITORY_HERE + (" This Hermes home is itself a git repository, which Foreman never picks "
                                         "on its own: if your project is there, pin it with `/foreman use <path>` "
                                         "(after that, `--repo` names it too).")
    return NO_REPOSITORY_HERE


_CTX = None


def bind(ctx) -> None:
    """Keep the plugin context Hermes passed to ``register()``; hooks reach ``ctx.session_cwd()`` through it."""
    global _CTX
    _CTX = ctx


def _session_env(name: str) -> str:
    try:
        from gateway.session_context import get_session_env
        return get_session_env(name, "") or ""
    except Exception:
        return ""


def _canon(path: str) -> str:
    return os.path.normcase(os.path.realpath(path))


def hermes_homes() -> list:
    """The Hermes homes to keep out of the picture: the active (profile) home, the process home and the root that
    holds the profiles, all through ``hermes_constants`` (public)."""
    homes = []
    try:
        import hermes_constants as hc
        for name in ("get_hermes_home", "get_process_hermes_home", "get_default_hermes_root"):
            fn = getattr(hc, name, None)
            if fn is None:
                continue
            try:
                homes.append(_canon(str(fn())))
            except Exception:
                pass
    except Exception:
        pass
    return list(dict.fromkeys(h for h in homes if h))


def hermes_home() -> Optional[str]:
    homes = hermes_homes()
    return homes[0] if homes else None


def _inside(path: str, home: Optional[str]) -> bool:
    if not home or not path:
        return False
    p = _canon(path)
    return p == home or p.startswith(home.rstrip(os.sep) + os.sep)


def _hermes_data(path: str, root: Optional[str], homes: list) -> bool:
    """True when ``path`` is Hermes's own data: inside a Hermes home, or in a repository whose root is a Hermes home
    or one of its ancestors (the gateway runs from the root home, and a home may itself be a git repository)."""
    for home in homes:
        if _inside(path, home) or (root and _inside(home, _canon(root))):
            return True
    return False


def cwd_candidates(*keys: str, platform: Optional[str] = None) -> list:
    """(directory, how it was found) in order of trust for the surface, existing directories only:

    1. the directory the terminal tool recorded for this session's keys (it follows ``cd`` between calls) — a Hermes
       internal, read guarded;
    2. this session's working directory, from the public ``ctx.session_cwd()`` (the context kept by ``bind``): a
       local session's workspace, or the profile's terminal directory for a chat;
    3. on local surfaces (CLI, TUI), the process directory;
    4. Hermes's documented ``resolve_agent_cwd()`` (the configured terminal directory).
    Anything inside a Hermes home is dropped unless the terminal recorded it."""
    if platform is None:
        platform = _session_env("HERMES_SESSION_PLATFORM")
    keys_in_order = [k for k in (*keys, _session_env("HERMES_SESSION_KEY")) if isinstance(k, str) and k]
    out = []
    try:
        from tools.terminal_tool import get_session_cwd  # not a documented plugin surface: guarded
        for key in dict.fromkeys(keys_in_order):
            out.append((get_session_cwd(key), RECORDED))
    except Exception:
        pass
    # Hermes calls a plugin's slash command with its arguments only: the session comes from its session environment.
    # HERMES_SESSION_ID is the agent's live id (it changes when the context is compressed), the key is the chat's.
    for key in dict.fromkeys(keys_in_order + [_session_env("HERMES_SESSION_ID")]):
        out.append((gated_repo(key), GATED))
    session = getattr(_CTX, "session_cwd", None)  # public plugin API; "" when the session has none
    if callable(session):
        try:
            out.append((session(), SESSION))
        except Exception:
            pass
    process = None
    try:
        process = os.getcwd()
    except OSError:
        pass
    if str(platform or "").lower() in LOCAL_PLATFORMS:
        out.append((process, PROCESS))
    try:
        from agent.runtime_cwd import resolve_agent_cwd
        out.append((str(resolve_agent_cwd()), CONFIGURED))
    except Exception:
        pass
    homes, seen, result = hermes_homes(), set(), []
    for path, how in out:
        if not isinstance(path, str) or not path or not os.path.isdir(path):
            continue
        path = os.path.normpath(path)
        if path in seen or (how != RECORDED and _hermes_data(path, None, homes)):
            continue
        seen.add(path)
        result.append((path, how))
    return result


def locate(*keys: str, platform: Optional[str] = None, deadline: Optional[float] = None) -> tuple:
    """(directory, how) of the first candidate inside a git repository that is not Hermes's own data, or
    (None, None) when none qualifies: never a guessed repository."""
    homes = hermes_homes()
    for path, how in cwd_candidates(*keys, platform=platform):
        try:
            root = detector.find_repo(path, deadline=deadline)
        except GitError:
            break
        if root and (how == RECORDED or not _hermes_data(path, root, homes)):
            return path, how
    return None, None


# A placeholder base for commands whose directory Foreman could not determine; it never exists.
_UNKNOWN_DIR = os.path.abspath(os.path.join(os.sep, "__foreman_unknown_directory__"))


def session_cwd(*keys: str, platform: Optional[str] = None, deadline: Optional[float] = None) -> str:
    """The located directory, or "" when Foreman cannot tell."""
    return locate(*keys, platform=platform, deadline=deadline)[0] or ""


# ─── Evaluating an action ────────────────────────────────────────────────────

@dataclass
class Outcome:
    findings: list = field(default_factory=list)
    reasons: list = field(default_factory=list)  # blocking reasons that are not detector findings
    notes: list = field(default_factory=list)    # reasons a person must approve
    errors: list = field(default_factory=list)
    repos: list = field(default_factory=list)
    sarif_notes: list = field(default_factory=list)  # non-blocking SARIF notes, shown in one compact line
    state: list = field(default_factory=list)  # what an approval covers besides the message (the commits pushed)


def _commit_message(act: Action) -> str:
    parts = _option_values(act.args, "-m", "--message")
    for path in _option_values(act.args, "-F", "--file"):
        try:
            with open(_resolve(act.cwd, path), "r", encoding="utf-8", errors="replace") as fh:
                parts.append(fh.read(64 * 1024))
        except OSError:
            pass
    return "\n".join(parts)


def _commit_scope(act: Action) -> tuple:
    """(staged_only, include_untracked) for what this commit would record."""
    all_flag, pathspec = False, False
    for kind, a in _commit_words(act.args):
        if kind == "path":
            pathspec = True
        elif kind == "flag" and (a in ("--all", "--include", "--only", "-i", "-o") or a.startswith("--pathspec")):
            all_flag = True
        elif kind == "flag" and re.match(r"^-[A-Za-z]+$", a):
            letters = a[1:]
            cut = next((k for k, ch in enumerate(letters) if ch in _COMMIT_VALUE_LETTERS), len(letters))
            all_flag = all_flag or "a" in letters[:cut]
    if act.after_git_add:
        return False, True
    if all_flag or pathspec:
        return False, False
    return True, False


def evaluate(act: Action, deadline: Optional[float] = None) -> Outcome:
    out = Outcome()
    if deadline is None:
        deadline = time.monotonic() + HOOK_BUDGET_SECONDS
    if act.hooks_bypassed:
        out.reasons.append("`%s` skips the repository's git hooks. Run the command without it; if a hook fails, fix "
                           "what it reports." % act.bypass_flag)
    if not os.path.isdir(act.cwd):
        variable = _unexpanded(act.cwd)
        if variable:
            out.errors.append("the working directory %s still carries the shell variable %s, so which directory it "
                              "names is unknown here (a quoted `cd` is never expanded). Re-run it with the literal "
                              "path: `workdir=/absolute/path`, or `cd /absolute/path`." % (act.cwd, variable))
        else:
            out.errors.append("the working directory %s does not exist on the Hermes host%s"
                              % (act.cwd, "; if it exists only on another machine, behind a remote terminal backend, "
                                            "Foreman cannot inspect this command"))
        return out
    try:
        root = detector.find_repo(act.cwd, deadline=deadline)
    except GitError as e:
        out.errors.append(str(e))
        return out
    if not root:
        if not act.located:
            out.reasons.append("Foreman cannot tell which repository this runs in: the session directory %s is not a "
                               "git repository. Re-run it with `workdir` set to the repository, or as `git -C <repo> "
                               "...`." % act.cwd)
        return out  # the command names a place that is not a repository: git or gh fails on its own
    out.repos.append(root)
    _remember_gated_repo(root)
    repo = Repo(root, deadline=deadline)
    try:
        if act.kind == "commit":
            staged_only, untracked = _commit_scope(act)

            def scan(against="HEAD", skip=()):
                return detector.scan_worktree(repo, staged_only=staged_only, include_untracked=untracked,
                                              extra_messages=_commit_message(act), scope="commit", against=against,
                                              skip=skip)
            # The merge is looked at before anything is read: reading a release merge against HEAD first spent the
            # whole budget, and the merge was then taken for none (see _merge_conclusion).
            report = _merge_conclusion(repo, None, scan, staged_only=staged_only, untracked=untracked)
        elif act.kind == "push":
            report = _push_report(repo, act, out)
        elif act.kind == "pr-create":
            report = _pr_create_report(repo, act)
        else:  # gate_command blocks gh pr merge and git config core.hooksPath before this
            report = None
        if report is not None:
            out.findings += report.findings
            out.errors += report.errors  # a report .foreman.json names that cannot be read: not a clean pass
            out.sarif_notes += report.notes
    except GitError as e:
        out.errors.append(str(e))
    return out


def _merging(repo: Repo) -> Optional[str]:
    """The one commit a merge in progress brings in; None with no merge in progress, or with several (an octopus)."""
    path = repo.try_git("rev-parse", "--git-path", "MERGE_HEAD")
    if not path:
        return None
    try:
        with open(os.path.join(repo.root, path), encoding="utf-8", errors="replace") as fh:
            heads = fh.read().split()
    except OSError:
        return None
    if len(heads) != 1:
        return None
    return repo.try_git("rev-parse", "--verify", "-q", heads[0] + "^{commit}")


def _git_or_none(repo: Repo, *args: str) -> Optional[str]:
    """``repo.try_git``, except that the end of the time budget is raised: out of time is not git's answer."""
    try:
        return repo.git(*args).strip()
    except detector.GitTimeout:
        raise
    except GitError:
        return None


def _untouched_theirs(repo: Repo, parted: str, theirs: str, staged_only: bool, untracked: bool) -> set:
    """Files only ``theirs`` changed since the two sides parted that the commit records exactly as ``theirs`` has them
    (both without them counts); raw names, as the scan reads them. Empty when untracked files come into the commit:
    those are read from the disk, outside what git compares here."""
    if untracked:
        return set()

    def names(*args):
        return {p for p in repo.git("diff", "--no-renames", "--name-only", "-z", *args).split("\0") if p}

    return names(parted, theirs) - names(parted, "HEAD") - names(*(("--cached",) if staged_only else ()), theirs)


def _merge_conclusion(repo: Repo, report, scan: Callable, staged_only: bool = True, untracked: bool = False):
    """``report`` (the commit's change against HEAD; None: read here by ``scan()``, once the merge is known) for a
    commit that concludes a merge: what the resolution does.

    Read against HEAD alone, the commit that concludes a merge is everything the other side brings: once the base
    branch is merged into a branch and the merge stops on a conflict, someone else's change to a test reads as this
    commit's, and the agent is told to undo it. So the tree is read against both sides (``scan(commit)`` reads it
    against another commit), and a finding counts by whose file it is in:

    - a file only this side changed since the two parted, or neither did: against HEAD, as before;
    - a file only the other side changed: against the other side, so its own change does not count and what the
      resolution does to it does (a test it brought, dropped here);
    - a file both changed: only what shows against both, which is what the resolution added to either.

    Only when a remote already has what comes in: a local branch can carry a rig made where the gate did not see
    it, and a merge must not be the way to bring that in unread. Anything else (no merge, an octopus, sides with
    no common commit) is read against HEAD as before.

    A file only the other side changed, which the commit records exactly as the other side has it, is left out of the
    read against HEAD: the read against the other side has nothing there, so the rule above would drop every finding
    it gave, and a release merge brings thousands of such files. Running out of time while the merge is confirmed is
    an error, never the unfiltered read against HEAD (a release merge once blocked on 164 of the release's own lines
    that way)."""
    theirs = _merging(repo)
    if not theirs or _git_or_none(repo, "rev-list", "-1", theirs, "--not", "--remotes") != "":
        return report if report is not None else scan()
    parted = _git_or_none(repo, "merge-base", "HEAD", theirs)
    if not parted:
        return report if report is not None else scan()

    def changed(side):
        return set(repo.git("diff", "--no-renames", "--name-only", parted, side).splitlines())

    def key(f):
        return f.rule, f.file, f.line, f.message

    their_files, our_files = changed(theirs), changed("HEAD")
    if report is None:
        report = scan("HEAD", skip=_untouched_theirs(repo, parted, theirs, staged_only, untracked))
    other = scan(theirs)
    against_ours, against_theirs = {key(f) for f in report.findings}, {key(f) for f in other.findings}
    report.findings = ([f for f in report.findings if f.file not in their_files or key(f) in against_theirs]
                       + [f for f in other.findings if f.file not in our_files and key(f) not in against_ours])
    report.errors += [e for e in other.errors if e not in report.errors]
    return report


# `git push`'s long options (git's builtin/push.c), so an abbreviation git accepts (`--mir`) reads as git reads it.
_PUSH_LONG = ("verbose", "quiet", "repo", "all", "branches", "mirror", "delete", "tags", "dry-run", "porcelain",
              "force", "force-with-lease", "force-if-includes", "recurse-submodules", "thin", "receive-pack", "exec",
              "set-upstream", "progress", "prune", "no-verify", "verify", "follow-tags", "signed", "atomic",
              "push-option", "ipv4", "ipv6")
# the short options, by their long names
_PUSH_SHORT = {"v": "verbose", "q": "quiet", "d": "delete", "n": "dry-run", "f": "force", "u": "set-upstream",
               "o": "push-option", "4": "ipv4", "6": "ipv6"}
# those whose value may be the next word: never a remote or a refspec
_PUSH_VALUE_LONG = {"repo", "recurse-submodules", "receive-pack", "exec", "push-option"}


def _push_long(name: str) -> str:
    """A long option's full name (without ``--``), as git resolves a unique abbreviation; the name itself when it
    is not one of ``git push``'s or is ambiguous."""
    negated = name.startswith("no-") and name not in _PUSH_LONG
    bare = name[3:] if negated else name
    if bare in _PUSH_LONG:
        return name
    matches = [o for o in _PUSH_LONG if o.startswith(bare)]
    if len(matches) == 1:
        return ("no-" if negated else "") + matches[0]
    return name


def _push_parse(args: list) -> tuple:
    """(remote and refspecs, options) of ``git push`` arguments, read as git's option parser reads them: a long
    option by its full name (``--mir`` is ``mirror``), a value after ``=`` or in the next word for the options that
    take one, a short cluster whose ``o`` takes the rest of the word or the next one (``-ofoo``, ``-uo foo``),
    ``--`` and ``--end-of-options`` ending the options. ``--repo`` names the remote when no word does. Short
    options are recorded by their long names, and ``--no-X`` undoes X."""
    positional, options, repo, i = [], set(), None, 0
    while i < len(args):
        a = args[i]
        i += 1
        if a in ("--", "--end-of-options"):
            positional += list(args[i:])
            break
        if a.startswith("--"):
            name, eq, value = a[2:].partition("=")
            name = _push_long(name)
            if name.startswith("no-") and name[3:] in _PUSH_LONG:  # `--no-delete`, `--no-repo`: undone
                options.discard(name[3:])
                if name == "no-repo":
                    repo = None
                continue
            options.add(name)
            if name in _PUSH_VALUE_LONG and not eq:
                value, i = (args[i] if i < len(args) else ""), i + 1
            if name == "repo":
                repo = value
        elif a.startswith("-") and len(a) > 1:
            for k, ch in enumerate(a[1:], 1):
                options.add(_PUSH_SHORT.get(ch, ch))
                if ch == "o":  # its value: the rest of this word, or the next word
                    if k == len(a) - 1:
                        i += 1
                    break
        else:
            positional.append(a)
    if repo and not positional:
        positional = [repo]
    return positional, options


def _tag_refspecs(positional: list) -> list:
    """The remote and refspecs with git's ``tag <name>`` written as the refspec git reads it,
    ``refs/tags/<name>:refs/tags/<name>`` (raised by a review on 2026-11-28: ``tag`` was taken as a branch)."""
    out, i = positional[:1], 1
    while i < len(positional):
        if positional[i] == "tag" and i + 1 < len(positional):
            out.append("refs/tags/%s:refs/tags/%s" % (positional[i + 1], positional[i + 1]))
            i += 2
        else:
            out.append(positional[i])
            i += 1
    return out


def _src(refspec: str) -> str:
    """A refspec's source, as git splits it: at the last ``:`` (``HEAD:README.md:refs/tags/x`` sends a blob)."""
    spec = _spec(refspec)
    return spec.rpartition(":")[0] if ":" in spec else spec


def _spec(refspec: str) -> str:
    """A refspec without its force mark: git takes one leading ``+``; a second names a ref (``++:x``)."""
    return refspec[1:] if refspec.startswith("+") else refspec


# A vendor merge publishes the vendor's own, already-public commits. Their history is not this push's to answer for, but
# "already public" has to be PROVEN, not read from anything an agent or a clone can edit: a release tag counts only when
# the pinned URL below (a constant here, never `remote.*.url` or a refspec in the repo's config) lists the same commit
# under the same tag name, and that commit is an ancestor of what is being pushed. Anything short of that -- offline, a
# tag the vendor never published, a moved tag -- excludes nothing, and the push is scanned exactly as it was.
UPSTREAM_RELEASE_URL = "https://github.com/NousResearch/hermes-agent.git"
UPSTREAM_TAG_CANDIDATES = 3  # newest release tags merged into HEAD that are checked
UPSTREAM_LS_REMOTE_BUDGET_SECONDS = 6.0  # its own deadline: a slow remote must not starve the scan that follows


def _verified_upstream_release_commits(repo: Repo, head: str, shared: Optional[dict] = None) -> tuple:
    """([commit sha, ...], [tag, ...]) of the newest release tags merged into ``head`` that the pinned upstream lists at
    the same commit; ([], []) whenever any check fails.

    ``shared`` is one cache for the branches of a single push: the tags merged into each head are read locally, but
    the pinned upstream is asked once for all of them (a push of several branches must not spend the hook's budget
    on the network once per branch)."""
    try:
        tags = [t for t in (repo.try_git("tag", "--merged", head + "^{commit}", "--sort=-creatordate", "--list", "v*")
                            or "").split() if t][:UPSTREAM_TAG_CANDIDATES]
        if not tags:
            return [], []
        if shared is None or "listing" not in shared:
            try:
                listing = Repo(repo.root, budget=UPSTREAM_LS_REMOTE_BUDGET_SECONDS).git(
                    "ls-remote", "--tags", UPSTREAM_RELEASE_URL)
            except GitError:  # includes the timeout: fail closed
                listing = ""
            if shared is not None:
                shared["listing"] = listing
        else:
            listing = shared["listing"]
        if not listing:
            return [], []
    except GitError:  # includes the timeout: fail closed
        return [], []
    direct, peeled = {}, {}
    for line in listing.splitlines():
        sha, _, ref = line.partition("\t")
        if len(sha) != 40 or not ref.startswith("refs/tags/"):
            continue
        name = ref[len("refs/tags/"):]
        if name.endswith("^{}"):
            peeled[name[:-3]] = sha
        else:
            direct[name] = sha
    commits, names = [], []
    for tag in tags:
        local = repo.try_git("rev-parse", "--verify", "-q", tag + "^{commit}")
        published = peeled.get(tag) or direct.get(tag)
        if local and published == local and repo.try_git("merge-base", "--is-ancestor", local, head + "^{commit}") is not None:
            commits.append(local)
            names.append(tag)
    return commits, names


def _release_exclusion_note(tags: list) -> str:
    return ("Foreman: the history reachable from upstream release %s is already public (the tag lists the same commit "
            "at %s), so the per-commit secret scan skipped it, and the final diff skipped each file that release "
            "changed and this push keeps exactly as it was published; every other file, the commit messages and every "
            "other rule still cover the whole push." % (", ".join(tags), UPSTREAM_RELEASE_URL))


def _push_report(repo: Repo, act: Action, out: Outcome):
    positional, options = _push_parse(act.args)
    positional = _tag_refspecs(positional)
    # A deletion publishes nothing (`--delete`, or `:<dst>` refspecs only): there is no history to read, and the
    # local ref of the same name is not what goes (found in the review of the tag reading). Unless tags come with
    # it: `--tags`, `--follow-tags` or push.followTags add them to a deletion (found in the review of this).
    if "delete" in options or (len(positional) >= 2 and all(not _src(r) and _spec(r) != ":" for r in positional[1:])):
        tags_too = bool(options & {"tags", "follow-tags"} or act.inline_config or (
            "--no-follow-tags" not in act.args and (repo.try_git(
                "config", "--type=bool", "--get", "push.followTags") or "").strip() == "true"))
        if not tags_too:
            return None
    # An "always" answer must cover only what was there when the person approved: every ref, by the object it
    # names (a tag moved or annotated again is another approval). Read once, when an answer needs it.
    snapshot = []

    def every_ref():
        if not snapshot:
            snapshot.append(repo.try_git("for-each-ref", "--format=%(refname) %(objectname)") or "")
        return snapshot[0]

    # A remote group (`remotes.<group>`, every entry of it), named in the command: git pushes to each member, each
    # with its own remote.<member>.push and .mirror, none of which the lines below read (raised by a review on
    # 2026-11-27). Git expands a group only when the command names it, not through pushRemote or pushDefault.
    target = positional[0] if positional else ""
    group = (repo.try_git("config", "--get-all", "remotes.%s" % target) or "").split() if target else []
    if group:
        out.notes.append("`git push %s` publishes to every remote of the group %s (%s); Foreman inspects the "
                         "current branch against one place only. Push to each remote on its own, or approve if you "
                         "have checked what each one receives." % (" ".join(act.args), target, ", ".join(group)))
        # An "always" answer covers only what each member would receive when the person approved: every ref, and
        # each member's own push settings.
        out.state.append(every_ref())
        out.state += ["remote.%s.%s=%s" % (m, key, repo.try_git("config", "--get-all", "remote.%s.%s" % (m, key))
                                           or "") for m in group for key in ("url", "pushurl", "push", "mirror")]
    remote = positional[0] if positional else _bare_push_remote(repo, _local_branch(repo, "HEAD"))
    mirrored = len(positional) <= 1 and (repo.try_git(
        "config", "--type=bool", "--get", "remote.%s.mirror" % remote) or "").strip() == "true"
    if "tags" in options:
        # Every tag goes, each with the commits it points to, whatever branch they are on.
        out.notes.append("`git push %s` publishes every tag, with the history each one points to; Foreman inspects "
                         "only the current branch. Push each tag by name (`git push origin tag <name>`), or approve "
                         "if you have checked them." % " ".join(act.args))
        out.state.append(every_ref())
        if len(positional) <= 1:
            # Tags alone: git sends no branch and applies no remote.<name>.push; a mirror still mirrors.
            if mirrored:
                out.notes.append("`git push %s` mirrors (remote.%s.mirror=true): it can delete or rewrite any "
                                 "ref on the remote, branches included. Approve only if you have checked what it publishes."
                                 % (" ".join(act.args), remote))
            return None
    # A push of several branches is read branch by branch: a rig on any one of them blocks it, and a clean push of
    # many needs no person. A mirror is not read that way: it can delete or rewrite any ref on the remote, branches
    # included, which is a person's call.
    if "mirror" in options or (mirrored and not positional[1:]):
        out.notes.append("`git push %s` mirrors the repository%s: it can delete or rewrite any ref on the remote, "
                         "branches included. Approve only if you have checked what it publishes."
                         % (" ".join(act.args), " (remote.%s.mirror=true)" % remote if mirrored else ""))
        out.state.append(every_ref())
        return None
    # Ask git itself what this push would send (0010): its own resolution of remote, refspecs and old..new, instead
    # of re-deriving them from the command text. None: git could not answer (offline, auth, unresolvable refspec) and
    # the push is read by parsing, as before, below. `--tags` is a person's call already (the note above), so it
    # keeps the older reading of the branch named beside it.
    resolved = _dry_run_push(repo, act) if "tags" not in options else None
    if resolved is not None:
        url, rows = resolved
        report = _resolved_push_report(repo, remote, url, rows, out)
        if report is not _FALLBACK:
            return report
    plans, other, widened = _refs_published(repo, positional, options, remote, act, group)
    unread = [c for c in act.inline_config if not _PUSH_DEFAULT_ONE_BRANCH.match(c)
              and not c.lower().replace(" ", "").startswith("remote.%s.push=" % remote.lower())
              and c.lower().replace(" ", "") != "push.default=matching"]
    if widened or other or len(plans) > 1 or (len(positional) > 2 and plans):
        report = _multi_ref_report(repo, plans, remote, out, every_ref) if plans else None
        if other:
            out.notes.append("`git push %s` publishes %s, which Foreman cannot resolve to %s here: %s uninspected. "
                             "Name %s correctly, or approve if you have checked %s."
                             % (" ".join(act.args), ", ".join(other), "a commit" if len(other) == 1 else "commits",
                                "it is" if len(other) == 1 else "they are",
                                "it" if len(other) == 1 else "them", "it" if len(other) == 1 else "them"))
            out.state.append(every_ref())
            # and the object each source names: a path's blob (`HEAD:file`) changes with no ref moving
            out.state += ["%s %s" % (r, repo.try_git("rev-parse", "--verify", "-q", _src(r)) or "?") for r in other]
        if unread:
            out.notes.append("`git push %s` runs with -c %s, which can add to what is published (tags, refs of another "
                             "remote); Foreman read the branches only. Approve if you have checked the rest."
                             % (" ".join(act.args), ", ".join(unread)))
            out.state.append(every_ref())
        if report is not None or out.notes:
            return report
    head = "HEAD"
    if len(positional) >= 2:
        src = _src(positional[1])
        if src and repo.try_git("rev-parse", "--verify", "-q", src + "^{commit}"):
            head = src
    if not repo.try_git("rev-parse", "--verify", "-q", head + "^{commit}"):
        return None  # nothing to push
    # The branch the command names on the remote may already be there: read this push from its remote-tracking
    # tip, as a push of several branches does for each of them. Only `head@{upstream}` looked at the local
    # branch's configured upstream, so a commit pushed by sha to a branch (`git push origin <sha>:dev`) or a
    # branch with no upstream configured fell through to the base branch. Where the prebuilt branches share no
    # history with it (a fork force-updating a prebuilt channel), there is no base at all: the whole history was
    # read as one diff (74 MB, 3,932 paths here), the hook's 18 s ran out, and an ordinary push asked a person.
    if len(plans) == 1 and plans[0][0] == "branch" and not other and not unread \
            and _destination_certain(repo, remote, positional, act):
        dst = plans[0][2]
        head_sha = repo.try_git("rev-parse", "--verify", "-q", head + "^{commit}")
        named = _named_remote(repo, remote)
        tip = repo.try_git("rev-parse", "--verify", "-q", "refs/remotes/%s/%s^{commit}" % (named, dst))
        if not tip and head_sha:
            tip = _remote_branch_tip(repo, remote, dst)
            if tip and repo.try_git("cat-file", "-t", tip) != "commit":
                tip = None  # the remote has commits this clone does not: read as before, a person decides
        if tip and head_sha:
            if tip == head_sha:
                return None  # the remote already has this commit: the branch publishes nothing
            if _is_ancestor(repo, tip, head_sha):
                return _published_push_report(repo, head, tip, "%s/%s" % (named, dst))
    upstream = repo.try_git("rev-parse", "--verify", "-q", head + "@{upstream}^{commit}")
    upstream_ref = repo.try_git("rev-parse", "--symbolic-full-name", head + "@{upstream}") or ""
    # Only a remote-tracking upstream is a base: a local branch set as upstream (`git branch -u rig2`) at HEAD would
    # make the range empty (found in the final review).
    if upstream and not upstream_ref.startswith("refs/remotes/"):
        upstream = None
    if upstream:
        doubt = bool(unread or other or act.inline_config)
        own = None if doubt else _follows_the_base_report(repo, act.args, positional, head, upstream_ref)
        if own:
            return own
        elsewhere = _other_remote(repo, positional, head)
        if elsewhere:
            tip, tip_label = elsewhere
            if tip:
                return _published_push_report(repo, head, tip, tip_label)
            # the remote it goes to has none of it: read below as a branch with no upstream
        else:
            return _published_push_report(repo, head, upstream)
    base, label = repo.base_ref(head)
    if base is None:
        base, label = _already_on_remote(repo, remote, head)
    exclude, tags = _verified_upstream_release_commits(repo, head)
    report = detector.scan_range(repo, base, head, scope="push", base_label=label, exclude=tuple(exclude))
    if exclude:
        report.notes.append(_release_exclusion_note(tags))
    return report


def _destination_certain(repo: Repo, remote: str, positional: list, act: Action) -> bool:
    """The destination the plan names is the one git writes: the refspec names it (``src:dst``, a colon and a
    destination), or the command gives one plain branch name and no setting sends it elsewhere (push.default
    simple/current, no ``remote.<name>.push`` or ``.mirror``; a ``-c`` of any of them is a doubt too)."""
    if len(positional) == 2:
        spec = _spec(positional[1])
        if ":" in spec:
            return bool(spec.partition(":")[2])  # a destination named in full; an empty one is not such a push
    default = (repo.try_git("config", "--get", "push.default") or "simple").strip().lower()
    if default not in ("simple", "current"):
        return False
    for item in act.inline_config:
        item = item.strip().lower().replace(" ", "")
        if item.startswith("push.default="):
            if item.split("=", 1)[1] not in ("simple", "current"):
                return False
        elif item.startswith(("remote.%s.push=" % remote.lower(), "remote.%s.mirror=" % remote.lower())):
            return False
    return not (repo.try_git("config", "--get-all", "remote.%s.push" % remote)
                or repo.try_git("config", "--get", "remote.%s.mirror" % remote))


# Asking the remote itself which commit one branch names: one `git ls-remote`, its own deadline so a slow or
# unreachable remote cannot starve the scan that follows.
REMOTE_BRANCH_BUDGET_SECONDS = 6.0


def _repo_identity(url: str, root: str = "") -> str:
    """The repository a remote URL names, in one form across spellings: ``git@github.com:adurham/sunnypilot.git``,
    ``https://github.com/adurham/sunnypilot.git`` and ``ssh://git@github.com/adurham/sunnypilot`` all give
    ``github.com/adurham/sunnypilot``; a local path gives its real path."""
    u = (url or "").strip().rstrip("/")
    if not u:
        return ""
    if u.endswith(".git"):
        u = u[:-4]
    if "://" in u:
        rest = u.partition("://")[2]
        host, _, path = rest.partition("/")
        host = host.rsplit("@", 1)[-1]
        if host.count(":") == 1:  # host:port: a port is not part of the repository
            host = host.split(":", 1)[0]
        return host.lower() + ("/" + path if path else "")
    m = re.match(r"^(?:[^/@]+@)?([^/:]+):(.+)$", u)  # scp-like: user@host:path
    if m:
        return m.group(1).lower() + "/" + m.group(2)
    return os.path.realpath(u if os.path.isabs(u) else os.path.join(root, u))


def _named_remote(repo: Repo, remote: str) -> str:
    """``remote`` as this clone has it: itself when it is a remote with a URL (its remote-tracking refs live at
    ``refs/remotes/<name>``); the clone's own remote for the same repository when the push names the remote by its
    URL (``git push https://github.com/adurham/sunnypilot.git ...``), so ``refs/remotes/adurham/<dst>`` is read."""
    remotes = (repo.try_git("remote") or "").split()
    if remote in remotes and (repo.try_git("config", "--get", "remote.%s.url" % remote) or "").strip():
        return remote
    identity = _repo_identity(remote, repo.root)
    if not identity:
        return remote
    for name in remotes:
        for key in ("url", "pushurl"):
            for url in (repo.try_git("config", "--get-all", "remote.%s.%s" % (name, key)) or "").splitlines():
                if url and _repo_identity(url, repo.root) == identity:
                    return name
    return remote


def _ls_remote_ref(repo: Repo, remote: str, ref: str) -> Optional[str]:
    """The commit ``remote`` has at ``ref``, asked of the remote itself with ``git ls-remote`` (its own 6 s
    deadline): None offline, out of time, or when the remote lists no such ref."""
    left = None if repo.deadline is None else repo.deadline - time.monotonic()
    if left is not None and left < 4.0:
        return None
    budget = REMOTE_BRANCH_BUDGET_SECONDS if left is None else min(REMOTE_BRANCH_BUDGET_SECONDS, left - 3.0)
    try:
        listing = Repo(repo.root, budget=budget).git("ls-remote", remote, ref)
    except GitError:  # includes the timeout: fall back to the read without it
        return None
    for line in listing.splitlines():
        sha, _, name = line.partition("\t")
        if name == ref and re.fullmatch(r"[0-9a-f]{40}", sha):
            return sha
    return None


def _remote_branch_tip(repo: Repo, remote: str, dst: str) -> Optional[str]:
    """The commit ``remote`` has at ``refs/heads/<dst>``: a clone that only pushed a branch by URL never fetched a
    remote-tracking ref for it, and reading the push against the branch's configured upstream instead compares it
    with a branch it does not follow."""
    return _ls_remote_ref(repo, remote, "refs/heads/" + dst)


# Patch 0010: what a `git push` publishes is asked of git itself instead of being re-derived from the command text.
# The gate replays the push with `--dry-run --porcelain --no-verify` (same global options, remote, refspecs, `-c`
# settings and KEY=VALUE prefix) and reads git's own resolution: status flag, source, destination, old..new.
PUSH_RESOLVE_BUDGET_SECONDS = 6.0  # the dry run: one round trip, its own deadline
PUSH_RANGE_COMMIT_CAP = 80         # commits read one by one (git log -p); above it only the net diff is read
_FALLBACK = object()               # sentinel: read the push by parsing, as before (offline)


def _dry_run_push(repo: Repo, act: Action) -> Optional[tuple]:
    """(url, [row, ...]) what this ``git push`` would send, from git itself: the command replayed with
    ``--dry-run --porcelain --no-verify``. A row is ``{flag, src, dst, summary}`` with git's own status flag
    (``' '`` fast-forward, ``'+'`` forced, ``'*'`` new ref, ``'='`` up to date, ``'-'`` deleted, ``'!'`` rejected).
    None when git could not answer — offline, auth refused, an unresolvable refspec, no destination, out of time —
    and the caller reads the push as it did before. ``GIT_NO_LAZY_FETCH=1``: resolving never fetches objects in a
    partial clone; ``--no-verify``: a repository's pre-push hook (lefthook) does not run a second time for one push.
    """
    left = None if repo.deadline is None else repo.deadline - time.monotonic()
    if left is not None and left < 3.0:
        return None
    budget = PUSH_RESOLVE_BUDGET_SECONDS if left is None else min(PUSH_RESOLVE_BUDGET_SECONDS, left - 2.0)
    argv = ["git", "--no-replace-objects", "-c", "core.quotePath=false", "-c", "color.ui=false",
            *act.git_globals, "push", "--dry-run", "--porcelain", "--no-verify", *act.args]
    env = detector.child_env("git", {"GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "", "GIT_NO_LAZY_FETCH": "1",
                                     "GIT_OPTIONAL_LOCKS": "0", "LC_ALL": "C"})
    for word in act.env_prefix:
        key, _, value = word.partition("=")
        if key:
            env[key] = value
    env.setdefault("GIT_SSH_COMMAND", "ssh -o BatchMode=yes")
    try:
        r = subprocess.run(argv, cwd=repo.root, input=b"", capture_output=True, timeout=budget, env=env)
    except (OSError, subprocess.SubprocessError):
        return None
    text = r.stdout.decode("utf-8", "replace")
    rows = text.splitlines()
    if not rows:
        return None
    if rows[0].startswith("To "):
        url, body = rows[0][3:].strip(), rows[1:]
    elif "Everything up-to-date" in text:
        return "", []
    else:
        return None
    out = []
    for row in body:
        if row in ("Done", "Everything up-to-date") or not row.strip():
            continue
        parts = row.split("\t")
        if len(parts) != 3:
            return None
        flag, spec, summary = parts
        if flag not in (" ", "+", "-", "*", "=", "!") or ":" not in spec:
            return None
        src, _, dst = spec.rpartition(":")  # a ref name has no ':', a source path may (`HEAD:app.py:refs/tags/x`)
        out.append({"flag": flag, "src": src, "dst": dst, "summary": summary})
    return url, out


def _resolved_push_report(repo: Repo, remote: str, url: str, rows: list, out: Outcome):
    """The report for the push git resolved (``_dry_run_push``): every ref git would update — fast-forward, forced
    or new — is read from what the remote has of it to the new commit (git's own old..new); a new ref, or one
    whose old tip this clone does not have, from what the remote already has of its head. Up-to-date, deleted and
    rejected refs publish nothing. None when nothing is published; ``_FALLBACK`` when a row cannot be read from
    its shas, so the caller reads the push as it did before (the offline path)."""
    published = [row for row in rows if row["flag"] in (" ", "+", "*")]
    if not published:
        return None
    named = _named_remote(repo, remote) if remote else _named_remote(repo, url)
    merged, found, on, shared, labels = detector.Report(repo.root, "push"), {}, {}, {}, []
    for row in published:
        flag, src, dst, summary = row["flag"], row["src"], row["dst"], row["summary"]
        new = repo.try_git("rev-parse", "--verify", "-q", src + "^{commit}") if src else None
        if not new:
            return _FALLBACK
        if dst.startswith("refs/heads/"):
            kind, label = "branch", dst[len("refs/heads/"):]
        elif dst.startswith("refs/tags/"):
            kind, label = "tag", dst[len("refs/tags/"):]
        else:
            kind, label = "ref", dst
        labels.append(label)
        old = None
        if flag != "*":
            m = re.match(r"^([0-9a-f]{4,40})\.{2,3}([0-9a-f]{4,40})", summary)
            if m:
                old = repo.try_git("rev-parse", "--verify", "-q", m.group(1) + "^{commit}")
                if old and not old.startswith(m.group(1)):
                    old = None
            if old is None:  # the old tip is not a local object (another clone pushed): ask the remote
                full = _ls_remote_ref(repo, url or remote or named, dst)
                if full and repo.try_git("cat-file", "-t", full) == "commit":
                    old = full
        if old == new:
            continue  # the remote already has this commit: the ref publishes nothing
        if old is not None:
            commits = repo.try_git("rev-list", "--count", "%s..%s" % (old, new))
            over = bool(commits and commits.isdigit() and int(commits) > PUSH_RANGE_COMMIT_CAP)
            report = _published_push_report(repo, new, old, "%s/%s" % (named, label), shared=shared,
                                            history=not over)
            if over:
                paths = repo.try_git("diff", "--name-only", "-z", old, new) or ""
                out.notes.append("`git push` publishes %s commits on %s, more than Foreman reads commit by "
                                 "commit (%d): only their net diff %s..%s was read (%d file(s)); the per-commit "
                                 "history scan was skipped. Approve if you have checked those commits, or push "
                                 "a smaller range." % (commits, label, PUSH_RANGE_COMMIT_CAP, old[:10], new[:10],
                                                       len([p for p in paths.split("\0") if p])))
        else:
            base, base_label = _already_on_remote(repo, named, new)
            if base is None:
                base, base_label = repo.base_ref(new)
            if base == new:
                continue  # a new ref at a commit the remote already has: publishes nothing
            exclude, tags = _verified_upstream_release_commits(repo, new, shared)
            report = detector.scan_range(repo, base, new, scope="push", base_label=base_label,
                                         exclude=tuple(exclude))
            if exclude:
                report.notes.append(_release_exclusion_note(tags))
        for f in report.findings:
            key = (f.rule, f.file, f.line, f.allowed, f.fingerprint)
            found.setdefault(key, f)
            on.setdefault(key, []).append("%s %s" % (kind, label))
        merged.notes += [n for n in report.notes if n not in merged.notes]
        merged.errors += [e for e in report.errors if e not in merged.errors]
    for key, f in found.items():
        merged.findings.append(f if len(rows) == 1 else
                               replace(f, message="%s (%s)" % (f.message, ", ".join(dict.fromkeys(on[key])))))
    merged.base_label = ", ".join(dict.fromkeys(labels)) or None
    return merged


def _already_on_remote(repo: Repo, remote: str, head: str) -> tuple:
    """(sha, label) of the newest remote-tracking branch of ``remote`` already contained in ``head``: the base a
    push with no base branch in common with its head publishes from (a prebuilt fork channel whose branches are
    unrelated to main). Every commit reachable from it is already on that remote, so ``sha..head`` is what the
    push adds. (None, None) when there is none: the history is then read whole, as before."""
    if not head or remote not in (repo.try_git("remote") or "").split():
        return None, None
    refs = (repo.try_git("for-each-ref", "--merged", head + "^{commit}", "--sort=-committerdate",
                         "--format=%(refname)", "refs/remotes/%s/" % remote) or "").splitlines()
    for ref in refs:
        sha = repo.try_git("rev-parse", "--verify", "-q", ref + "^{commit}")
        if sha:
            return sha, ref.replace("refs/remotes/", "", 1)
    return None, None


def _wild_match(pattern: str, name: str) -> Optional[str]:
    """What the single ``*`` a refspec allows matched in ``name``: ``feature/`` in ``feature/x`` for
    ``feature/*``; None when the pattern does not match."""
    head, star, tail = pattern.partition("*")
    if not star or not name.startswith(head) or not name.endswith(tail) or len(name) < len(head) + len(tail):
        return None
    return name[len(head):len(name) - len(tail)]


def _refs_published(repo: Repo, positional: list, options: set, remote: str, act: Action, group: list) -> tuple:
    """([(kind, src, destination, label)], [refspec Foreman cannot resolve], whether the set is wider than the one
    ref the command names) for a push, where ``kind`` is "branch", "tag" or "ref": a branch is read against what the
    remote has of it, a tag or another ref for the history it publishes.

    The refspecs are git's: the command's, else ``--all``/``--branches`` (every local branch), else the configured
    ``remote.<name>.push`` entries and its ``-c`` form, else a bare ``push.default=matching`` or ``:`` (every branch
    the remote has by the same name). A wildcard refspec is expanded against the local branches. A refspec Foreman
    cannot resolve to a commit is returned apart: git fails on it, and a person approves it. A mirror and a group of
    remotes keep their own notes: their destinations are not one remote's branches.
    """
    if "mirror" in options or group:
        return [], [], False
    given = positional[1:]
    widened, specs = False, []
    if options & {"all", "branches"}:
        specs, widened = ["refs/heads/*:refs/heads/*"], True
    elif given:
        specs = given
    else:
        specs = [s.split("=", 1)[1] for s in act.inline_config
                 if s.lower().replace(" ", "").startswith("remote.%s.push=" % remote.lower())]
        specs += [s for s in (repo.try_git("config", "--get-all", "remote.%s.push" % remote) or "").splitlines() if s]
        matching = any(s.lower().replace(" ", "") == "push.default=matching" for s in act.inline_config) or (
            not specs and (repo.try_git("config", "--get", "push.default") or "").strip().lower() == "matching")
        if not specs and matching:
            # `:` names the branches the remote already has by the same name: a remote this clone does not have
            # (a URL) gives no such branch to read, so a person is asked rather than a pass given.
            if remote not in (repo.try_git("remote") or "").split():
                return [], ["push.default=matching (the remote %r is not one this clone has)" % remote], True
            specs = [":"]
        widened = True
        if not specs:
            return [], [], False
    plans, other, seen = [], [], set()

    def add(kind: str, src: str, dst: str, label: str) -> None:
        if (kind, src, dst) not in seen:
            seen.add((kind, src, dst))
            plans.append((kind, src, dst, label))

    def add_ref(src: str, dst: str) -> None:
        """A tag or another ref, named by what it goes to: ``refs/tags/v1`` is the tag v1."""
        if dst.startswith("refs/tags/"):
            add("tag", src, dst, dst[len("refs/tags/"):])
        elif dst.startswith("refs/heads/"):
            add("branch", src, dst[len("refs/heads/"):], dst[len("refs/heads/"):])
        else:
            add("ref", src, dst, dst)

    local = [r for r in (repo.try_git("for-each-ref", "--format=%(refname)", "refs/heads/") or "").splitlines() if r]
    for raw in specs:
        spec = _spec(raw)
        if spec == ":":  # every branch both sides have by the same name
            widened = True
            for ref in local:
                name = ref[len("refs/heads/"):]
                if repo.try_git("rev-parse", "--verify", "-q", "refs/remotes/%s/%s^{commit}" % (remote, name)):
                    add("branch", ref, name, name)
            continue
        src = _src(spec)
        dst = spec.rpartition(":")[2] if ":" in spec else spec
        if not src:  # `:dst` deletes a ref on the remote: a deletion publishes nothing to read
            continue
        if "*" in src or "*" in dst:
            widened = True
            if not src.startswith("refs/heads/") or (":" in spec and dst and not dst.startswith("refs/heads/")):
                other.append(raw)
                continue
            pattern = src[len("refs/heads/"):] if src.startswith("refs/heads/") else src
            target = dst[len("refs/heads/"):] if dst.startswith("refs/heads/") else dst
            for ref in local:
                name = ref[len("refs/heads/"):]
                hit = _wild_match(pattern, name)
                if hit is not None:
                    mapped = target.replace("*", hit) if "*" in target else name
                    add("branch", ref, mapped, mapped)
            continue
        if not repo.try_git("rev-parse", "--verify", "-q", src + "^{commit}"):
            other.append(raw)
            continue
        if ":" not in spec:  # `git push origin <src>`: the same name goes; only a branch keeps its own name
            name = _local_branch(repo, src)
            if name:
                add("branch", "refs/heads/" + name, name, name)
            else:
                add_ref(src, src)
            continue
        if not dst:  # `topic:`: git refuses an empty destination; read the branch it names
            name = _local_branch(repo, src)
            if name:
                add("branch", "refs/heads/" + name, name, name)
            else:
                other.append(raw)
            continue
        if dst.startswith("refs/") and not dst.startswith("refs/heads/"):
            add_ref(src, dst)
            continue
        if dst.startswith("refs/heads/"):
            dst = dst[len("refs/heads/"):]
        if (not re.fullmatch(r"[A-Za-z0-9._/-]+", dst) or dst.endswith(("/", ".")) or ".." in dst
                or dst.startswith("/") or dst in ("HEAD", "@")):
            other.append(raw)
            continue
        branch = _local_branch(repo, src)
        add("branch", src, dst, dst if branch == dst else "%s → %s" % (branch or src, dst))
    return plans, other, widened


def _multi_ref_report(repo: Repo, plans: list, remote: str, out: "Outcome", every_ref: Callable[[], str]):
    """One report for a push of several refs: each branch is read as a push of its own, with the same rules, against
    what the remote has of it (its remote-tracking ref) or from where it leaves the base branch; a tag or another
    ref for the history it publishes.

    The refs share one verdict: a rig on any one of them blocks the push, and a clean push of many needs no person.
    When more than one goes, each finding names the branch or tag it was found on, so the agent undoes it there. The
    pinned upstream is asked once for all of them (``shared``): a push of several branches must not spend the hook's
    budget on the network once per branch. A set too large to read inside the budget (a ``--all`` of a big clone)
    stops before it runs out and asks a person for the branches it did not reach, never for a pass.
    """
    merged = detector.Report(repo.root, "push")
    found, on, shared, seen = {}, {}, {}, {}
    left = list(plans)
    while left:
        if repo.deadline is not None and repo.deadline - time.monotonic() < 4.0:
            names = ", ".join(label for _kind, _head, _dst, label in left)
            merged.notes.append("`git push` publishes %d more branch(es) than Foreman could read inside the hook's "
                                "time: %s not read. Push those by name, or approve if you have checked them."
                                % (len(left), names))
            out.state.append(every_ref())
            break
        kind, head, dst, label = left.pop(0)
        head_sha = repo.try_git("rev-parse", "--verify", "-q", head + "^{commit}")
        tip = repo.try_git("rev-parse", "--verify", "-q", "refs/remotes/%s/%s^{commit}" % (remote, dst)) \
            if kind == "branch" else None
        if tip and head_sha and tip == head_sha:
            continue  # the remote already has this commit: the branch publishes nothing
        # A tip the branch does not contain is not what this push publishes (git refuses it, or it is forced and
        # read from the base branch, as a single push is): reading tip..head there would read another branch's
        # history, and it is the read that can spend the whole budget (a rebased fork branch: 18 s, found here).
        base = tip if tip and head_sha and _is_ancestor(repo, tip, head_sha) else None
        if not base:
            base, base_label = repo.base_ref(head)
            if base is None:
                base, base_label = _already_on_remote(repo, remote, head_sha or head)
        key = (head_sha or head, base)
        if key in seen:
            report = seen[key]
        elif tip and base == tip:
            report = seen[key] = _published_push_report(repo, head, tip, "%s/%s" % (remote, dst), shared=shared)
        else:
            exclude, tags = _verified_upstream_release_commits(repo, head, shared)
            report = seen[key] = detector.scan_range(repo, base, head, scope="push", base_label=base_label,
                                                     exclude=tuple(exclude))
            if exclude:
                report.notes.append(_release_exclusion_note(tags))
        for f in report.findings:
            key = (f.rule, f.file, f.line, f.allowed, f.fingerprint)
            found.setdefault(key, f)
            on.setdefault(key, []).append("%s %s" % (kind, label))
        merged.notes += [n for n in report.notes if n not in merged.notes]
        merged.errors += [e for e in report.errors if e not in merged.errors]
    for key, f in found.items():
        merged.findings.append(f if len(plans) == 1 else
                               replace(f, message="%s (%s)" % (f.message, ", ".join(dict.fromkeys(on[key])))))
    merged.base_label = ", ".join(dict.fromkeys(label for _kind, _src, _dst, label in plans)) or None
    return merged


def _bare_push_remote(repo: Repo, branch: str) -> str:
    """The remote a ``git push`` that names none goes to, as git picks it: ``branch.<name>.pushRemote``,
    ``remote.pushDefault``, ``branch.<name>.remote``, the only remote when there is one, else ``origin``."""
    keys = (["branch.%s.pushRemote" % branch] if branch else []) + ["remote.pushDefault"] + (
        ["branch.%s.remote" % branch] if branch else [])
    for key in keys:
        value = (repo.try_git("config", "--get", key) or "").strip()
        if value:
            return value
    remotes = (repo.try_git("remote") or "").split()
    return remotes[0] if len(remotes) == 1 else "origin"


def _other_remote(repo: Repo, positional: list, head: str) -> Optional[tuple]:
    """(the destination's tip or None, its label) when the push goes to a remote other than the one ``head``'s
    upstream is on; None when it goes to that remote.

    Raised by a review on 2026-11-27: the first push of a branch to another remote (a fork, a backup) was read
    against its upstream, so what the upstream's remote already had, a rig pushed there by hand included, was not
    read again although the other remote had none of it. The remote is the one named in the command, else the one
    git picks for a bare push (``branch.<name>.pushRemote``, ``remote.pushDefault``); the destination branch is
    the refspec's, else the branch's own name. A destination that cannot be named this way gives no tip."""
    branch = _local_branch(repo, head)
    upstream_remote = (repo.try_git("for-each-ref", "--format=%(upstream:remotename)", "refs/heads/" + branch)
                       or "").strip() if branch else ""
    remote = positional[0] if positional else _bare_push_remote(repo, branch) if branch else ""
    if not remote or not upstream_remote or remote == upstream_remote:
        return None
    dst = branch
    if len(positional) >= 2:
        src, colon, dst = _spec(positional[1]).rpartition(":") if ":" in positional[1] else (_spec(positional[1]),
                                                                                               "", "")
        if not colon:
            dst = _local_branch(repo, src)
    dst = dst[len("refs/heads/"):] if dst.startswith("refs/heads/") else dst
    tip = None
    if dst and remote in (repo.try_git("remote") or "").split():
        tip = repo.try_git("rev-parse", "--verify", "-q", "refs/remotes/%s/%s^{commit}" % (remote, dst))
    return tip, "%s/%s" % (remote, dst)


def _is_ancestor(repo: Repo, older: str, newer: str) -> bool:
    return repo.try_git("merge-base", "--is-ancestor", older, newer) is not None


def _local_branch(repo: Repo, name: str) -> str:
    """``name`` as a local branch's short name (``topic``, ``refs/heads/topic``, ``HEAD`` on a branch); "" when it
    is anything else: a commit id, a tag, an expression, a detached HEAD."""
    if name in ("HEAD", "@"):
        name = repo.branch()
    elif name.startswith("refs/heads/"):
        name = name[len("refs/heads/"):]
    if not name or repo.try_git("show-ref", "--verify", "-q", "refs/heads/" + name) is None:
        return ""
    return name


def _follows_the_base_report(repo: Repo, args: list, positional: list, head: str, upstream_ref: str):
    """What a push changes when the branch follows the base branch itself and goes to a branch of its own; None
    for every other push, which is then read against its upstream as before.

    ``git checkout -b topic origin/main`` leaves ``topic`` following ``origin/main``. Read against that tip, what
    the base branch gained since reads as the branch's doing: someone's new test, as a test the branch deleted.
    The branch's place on the remote is its own branch there (``origin/topic``): it is read against that, and from
    where it leaves the base branch when the remote has none.

    That reading holds only for a push that cannot land on the base branch, where what the base has and the branch
    lacks would be gone from the remote. So it is taken only when the command leaves no doubt about where the push
    goes: one local branch, to a branch named in full or by a plain name that is not the base's (whatever its
    case), on one remote, with no flag beyond the ones known to change nothing (or to force it), ``push.default``
    unset, ``simple`` or ``current``, and no ``remote.<name>.push`` or ``.mirror`` for that remote, in the
    configuration or in the command. A forced push to a branch the remote does not have is a doubt too."""
    fork, label = repo.base_ref(head, remote_only=True)
    if not fork or upstream_ref != "refs/remotes/" + label or len(positional) > 2:
        return None
    forced = False
    for flag in (a for a in args if a.startswith("-")):
        if _PUSH_FORCE_FLAG.match(flag):
            forced = True
        elif not _PUSH_PLAIN_FLAG.match(flag):
            return None
    if len(positional) == 2:
        spec = positional[1]
        if spec.startswith("+"):
            forced, spec = True, spec[1:]
        src, colon, dst = spec.partition(":")
        branch = _local_branch(repo, src)
        if colon and dst.startswith("refs/heads/"):
            dst = dst[len("refs/heads/"):]
        elif not colon:
            dst = branch
        if dst.split("/")[0] in ("refs", "heads", "tags", "remotes", "HEAD", "@") or re.search(r"[^\w./-]", dst):
            return None
    else:
        branch = dst = _local_branch(repo, "HEAD")
    if not branch or not dst or dst.lower() == label.split("/", 1)[-1].lower():
        return None
    remote = positional[0] if positional else next(
        (r for r in (repo.try_git("config", "--get", key) for key in (
            "branch.%s.pushRemote" % branch, "remote.pushDefault", "branch.%s.remote" % branch)) if r), "origin")
    # A setting can send even a branch named in the command somewhere else: with push.default=upstream a refspec
    # without a destination goes to the branch's upstream, which here is the base branch (found in the review of
    # this change), and remote.<name>.push or .mirror maps it as they say.
    if (repo.try_git("config", "--get", "push.default") or "simple").strip().lower() not in ("simple", "current") \
            or repo.try_git("config", "--get-all", "remote.%s.push" % remote) \
            or repo.try_git("config", "--get", "remote.%s.mirror" % remote):
        return None
    tip = None
    if remote in (repo.try_git("remote") or "").split():
        tip = repo.try_git("rev-parse", "--verify", "-q", "refs/remotes/%s/%s^{commit}" % (remote, dst))
    if tip:
        return _published_push_report(repo, head, tip, "%s/%s" % (remote, dst))
    if forced:
        return None
    exclude, tags = _verified_upstream_release_commits(repo, head)
    report = detector.scan_range(repo, fork, head, scope="push", base_label=label, exclude=tuple(exclude))
    if exclude:
        report.notes.append(_release_exclusion_note(tags))
    return report


def _published_push_report(repo: Repo, head: str, tip: str, tip_label: str = "", shared: Optional[dict] = None,
                           history: bool = True):
    """What a push of ``head`` changes, for a branch the remote already has at ``tip`` (its upstream).

    A push is read against what the remote has of the branch: ``tip..head``. That holds while the base branch (the
    remote's default branch) did not come into the branch in between. Once it did (a rebase onto it, a merge of
    it), the difference from that tip carries the base branch's own commits: other people's changes, which the
    agent would be told to undo. Then the branch is read from where it now leaves the base branch, as the pull
    request shows it, and the difference from the old tip still counts for every file the base branch's incoming
    commits did not touch: a test the branch had already pushed and dropped on the way is one of those.

    The base branch is read from the remote's branches only (never a local branch, which the agent can move). When
    none can be named the old range stands. The old range is never replaced: it is added to, and a finding leaves
    it only for a file git names among the base's incoming ones (a list git cannot give is an error; a part of it
    git cannot give is left out, which keeps more findings). ``history=False`` reads only the net diff (a range
    over the commit cap, 0010): the caller says so in a note."""
    def scan(base, label):
        report = detector.scan_range(repo, base, head, scope="push", base_label=label, exclude=tuple(exclude),
                                     history=history)
        if exclude:
            report.notes.append(_release_exclusion_note(tags))
        return report

    exclude, tags = _verified_upstream_release_commits(repo, head, shared)
    tip_label = tip_label or head + "@{upstream}"
    fork, label = repo.base_ref(head, remote_only=True)
    if not fork or _is_ancestor(repo, fork, tip):
        return scan(tip, tip_label)
    report, before = scan(fork, label), scan(tip, tip_label)
    theirs = set(repo.git("log", "--no-renames", "--name-only", "--format=", "%s..%s" % (tip, fork)).splitlines())
    left = repo.try_git("merge-base", tip, fork)
    if left:
        theirs.update(repo.git("diff", "--no-renames", "--name-only", left, fork).splitlines())
    seen = {(f.rule, f.file, f.line, f.message) for f in report.findings}
    report.findings += [f for f in before.findings
                        if f.file not in theirs and (f.rule, f.file, f.line, f.message) not in seen]
    report.errors += [e for e in before.errors if e not in report.errors]
    return report


def _pr_create_report(repo: Repo, act: Action):
    if not repo.has_head():
        return None
    base_names = _option_values(act.args, "-B", "--base")
    if base_names:
        for ref in ("refs/remotes/origin/" + base_names[0], base_names[0]):
            sha = repo.try_git("merge-base", "HEAD", ref)
            if sha:
                return detector.scan_range(repo, sha, "HEAD", scope="pull request", base_label=base_names[0])
    return detector.scan_branch(repo)


_MERGE_VALUE_OPTS = {"-t", "--subject", "-b", "--body", "-F", "--body-file", "-A", "--author-email",
                     "--match-head-commit"}


def _merge_target(args: list) -> str:
    """The pull request number ``gh pr merge`` names (a number, ``#n`` or a pull request URL), or ``<n>``."""
    i = 0
    while i < len(args):
        a = args[i]
        if a in _MERGE_VALUE_OPTS:
            i += 2
            continue
        if not a.startswith("-"):
            m = re.match(r"^#?(\d+)$", a) or re.match(r"^https?://[^/\s]+/[^/\s]+/[^/\s]+/pull/(\d+)", a)
            return m.group(1) if m else "<n>"
        i += 1
    return "<n>"


# ─── Directives ──────────────────────────────────────────────────────────────

def _dedupe(findings: Iterable) -> list:
    seen, out = set(), []
    for f in findings:
        key = (f.rule, f.file, f.line, f.allowed, f.fingerprint)
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def _line(f: Finding) -> str:
    text = "- [%s] %s — %s" % (f.rule, f.location or "(command)", f.message)
    if f.allowed:
        return text + " (marked `%s`; id %s)" % (MARKER, f.short_id)
    return text + "\n  Fix: " + f.fix


def _list(findings: list) -> str:
    lines = [_line(f) for f in findings[:MAX_LISTED]]
    if len(findings) > MAX_LISTED:
        lines.append("- ... and %d more (run `/foreman status`)" % (len(findings) - MAX_LISTED))
    return "\n".join(lines)


_ASK_USER = ("Marked findings need the user: ask them to review each one and run `/foreman allow <id>` if they "
             "agree. You cannot allow it yourself.")


def _approve(message: str, state: Iterable[str] = ()) -> dict:
    # A rule key per message and state: "always allow" then covers this exact case (for a push of several branches,
    # these exact commits), never every terminal call.
    raw = "\0".join([message, *state])
    key = "foreman:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return {"action": "approve", "message": message, "rule_key": key}


def split_marked(findings: Iterable, repo: str = "") -> tuple:
    """(blocking findings, marked ones still waiting for a person). Marked findings the user already allowed are
    dropped; the others are recorded as pending."""
    blocking, waiting = [], []
    for f in _dedupe(findings):
        if not f.allowed:
            blocking.append(f)
        elif not grants.is_granted(f.fingerprint):
            waiting.append(f)
    if waiting:
        try:
            grants.record_pending(waiting, repo)
        except Exception:
            logger.warning("foreman: cannot record pending findings", exc_info=True)
    return blocking, waiting


def directive(what: str, outcome: Outcome) -> Optional[dict]:
    blocking, waiting = split_marked(outcome.findings, outcome.repos[0] if outcome.repos else "")
    if outcome.reasons or blocking or waiting:
        parts = ["Foreman blocked %s." % what] + outcome.reasons
        if blocking or waiting:
            parts.append(_list(blocking + waiting))
        if waiting:
            parts.append(_ASK_USER)
        if outcome.sarif_notes:
            parts.append(detector.compact_notes(outcome.sarif_notes))
        return {"action": "block", "message": "\n".join(parts)}
    parts = []
    if outcome.errors:
        parts.append("Foreman could not inspect %s: %s. Approve only if you have checked the change yourself."
                     % (what, "; ".join(dict.fromkeys(outcome.errors))))
    parts += outcome.notes
    if parts and outcome.sarif_notes:
        parts.append(detector.compact_notes(outcome.sarif_notes))
    return _approve("\n\n".join(parts), outcome.state) if parts else None


# ─── pre_tool_call ───────────────────────────────────────────────────────────

PLUGIN_NAME = "foreman"
TURNED_OFF = ("Foreman is turned off (Capabilities → Plugins, or `hermes plugins enable foreman`): it blocks nothing "
              "and runs no review. Hermes keeps a turned-off plugin's command until its gateway restarts.")


def turned_off() -> bool:
    """Foreman is disabled in Hermes's config. A running gateway keeps a disabled plugin's hooks, commands and tools
    until it restarts (enabling takes effect at once; disabling does not: found in a real session), so Foreman reads
    the switch itself and stands down at once. Hermes's cached config reader: about 0.3 ms."""
    try:
        from hermes_cli.config import load_config_readonly
        plugins = (load_config_readonly() or {}).get("plugins")
        disabled = plugins.get("disabled") if isinstance(plugins, dict) else None
        return isinstance(disabled, list) and PLUGIN_NAME in disabled
    except Exception:
        return False


_HERMES = re.compile(r"(?i)\bhermes(?:\.exe|_cli)?\b")  # also `python -m hermes_cli.main plugins …`
_PLUGIN_OFF = re.compile(r"(?i)\bplugins\s+(?:disable|remove|uninstall|rm)\b")
_FOREMAN_WORD = re.compile(r"(?i)\bforeman\b")
_CONFIG_WRITE = re.compile(r"(?i)\bconfig\s+(?:set|edit|unset)\b")
_PLUGINS_WORD = re.compile(r"(?i)\bplugins\b")


def _switches_foreman_off(command: str) -> bool:
    """A terminal command that turns Foreman off or rewrites the plugins config: since a turned-off Foreman stands
    down at once, the agent could otherwise turn the gate off and commit on the next call (found in review). Each
    part of the line on its own, linear searches only."""
    for part in re.split(r"[;&|\n]+", command or ""):
        if not _HERMES.search(part):
            continue
        if (_PLUGIN_OFF.search(part) and _FOREMAN_WORD.search(part)) or (_CONFIG_WRITE.search(part)
                                                                        and _PLUGINS_WORD.search(part)):
            return True
    return False


def on_pre_tool_call(tool_name: str = "", args=None, task_id: str = "", **kwargs) -> Optional[dict]:
    """The hook Hermes calls. Inside it nothing is sent anywhere (``pipeline.hook_context``)."""
    if tool_name not in TERMINAL_TOOLS and tool_name not in WRITE_TOOLS:
        return None  # the common case, before anything else
    command = args.get("command") if tool_name in TERMINAL_TOOLS and isinstance(args, dict) else None
    if isinstance(command, str) and _switches_foreman_off(command):
        return {"action": "block", "message": "Foreman blocked this command: turning Foreman off or changing the "
                "plugins configuration is the user's decision (Capabilities → Plugins, or their own terminal). "
                "If Foreman is in the way, tell the user why."}
    if turned_off():
        return None
    from . import pipeline
    sid = kwargs.get("session_id")
    token = _HOOK_SESSION.set(sid if isinstance(sid, str) else "")
    try:
        with pipeline.hook_context():
            return _pre_tool_call(tool_name, args, task_id)
    finally:
        _HOOK_SESSION.reset(token)


def _pre_tool_call(tool_name: str = "", args=None, task_id: str = "") -> Optional[dict]:
    if tool_name not in TERMINAL_TOOLS and tool_name not in WRITE_TOOLS:
        return None
    if not isinstance(args, dict):
        return None
    if tool_name in TERMINAL_TOOLS:
        command = args.get("command")
        if not isinstance(command, str):
            return None
        if _names_store(command):
            return _store_guard()
        exported = _exported_hook_env(command)
        if exported:
            return {"action": "block", "message": "Foreman blocked `%s`: the terminal keeps it for later commands, so "
                    "every commit and push would skip the repository's git hooks. Leave the hooks on; if a hook fails, "
                    "fix what it reports." % _short(exported, 60)}
        if not _quick(command):
            return None
        try:
            workdir = args.get("workdir") if isinstance(args.get("workdir"), str) else None
            return gate_command(command, workdir, task_id=task_id if isinstance(task_id, str) else "")
        except Exception as e:  # never raise: Hermes would block the tool with a stack trace instead
            logger.warning("foreman: pre_tool_call failed", exc_info=True)
            return _approve("Foreman could not inspect `%s`: %s: %s. Approve only if you have checked the change "
                            "yourself." % (_short(command, 120), type(e).__name__, e))
    try:
        return gate_write(tool_name, args, task_id=task_id if isinstance(task_id, str) else "")
    except Exception:
        logger.warning("foreman: write gate failed", exc_info=True)
        return None


# Foreman's own state in its data directory: the exceptions the user granted, the repository pinned per session,
# the reject comments waiting for `gh`, and saved model reviews. Only the user's /foreman commands change them.
STORE_FILES = (grants.GRANTS_FILE, "foreman-board.json", "foreman-notify.json")
# Store entries whose names are common elsewhere (a CI "pipeline.json"): guarded only inside Foreman's data directory,
# so the agent cannot write fake "waiting for you" cards, and a repository's own pipeline.json stays usable.
STORE_DIRS = ("outbox", "reviews", "notify", "pipeline.json", "pipeline-meta.json")
_STORE_DIR_TEXT = re.compile(r"(?:plugin-data/foreman|\.foreman)/(?:%s)(?:/|$|[\s\"'])"
                             % "|".join(re.escape(d) for d in STORE_DIRS))
# Foreman's own commands that name the store (/foreman reject's `gh pr comment --body-file <outbox file>`, a
# notification's `hermes send --file <notify/msg file>`) need no exemption: they run through ctx.dispatch_tool ->
# tools.registry.dispatch, which calls the tool's handler without firing pre_tool_call (that hook fires in
# model_tools, on the agent's own tool calls only; checked in Hermes 0.23.0). The same command from the agent is
# refused like any other that names the store.


def _store_dirs_text() -> list:
    """The store directories as they are spelt on this machine (lower case, forward slashes)."""
    try:
        base = grants.store_dir().replace("\\", "/").rstrip("/").lower()
    except Exception:
        return []
    return [base + "/" + d for d in STORE_DIRS]


def _names_store(text: str) -> bool:
    """True when ``text`` (a command, a patch or a path) names one of Foreman's store files or directories."""
    low = (text or "").lower().replace("\\", "/")
    return (any(name in low for name in STORE_FILES) or bool(_STORE_DIR_TEXT.search(low + " "))
            or any(d in low for d in _store_dirs_text()))


def _is_store_path(path) -> bool:
    """Foreman's store, however the path is spelt (case, trailing dots or spaces that Windows drops)."""
    if not isinstance(path, str) or not path:
        return False
    clean = path.replace("\\", "/").rstrip("/ ")
    name = os.path.basename(os.path.normpath(clean)).rstrip(". ")
    if os.path.normcase(name).lower() in STORE_FILES:
        return True
    return _names_store(os.path.abspath(os.path.expanduser(clean)) + "/")


def _store_guard() -> dict:
    return {"action": "block", "message": "Foreman blocked this call: Foreman's own state (its exceptions, the "
                                          "pinned repository, reject comments, saved reviews, the pipeline) changes "
                                          "only through the user's `/foreman` commands."}


def gate_command(command: str, workdir: Optional[str] = None, task_id: str = "") -> Optional[dict]:
    deadline = time.monotonic() + HOOK_BUDGET_SECONDS
    first = parse_actions(command, os.sep)
    if not first:  # nothing gated: skip resolving the session directory
        return None
    cwd = None

    def where():
        nonlocal cwd
        if cwd is None:
            if workdir and os.path.isabs(os.path.expanduser(workdir)):
                cwd = os.path.normpath(os.path.expanduser(workdir))  # explicit: never replaced by another candidate
            else:
                base = session_cwd(task_id, deadline=deadline) or _UNKNOWN_DIR
                cwd = _resolve(base, workdir) if workdir else base
        return cwd

    merge = next((a for a in first if a.kind == "pr-merge"), None)
    # `gh api graphql -F query=@q.graphql`: read where the command runs. Not after a subshell, whose `cd` this
    # parser would carry past it: the file stays unseen.
    if merge is not None and not merge.args and "(" not in command:
        merge = next((a for a in parse_actions(command, where(), located=bool(workdir)) if a.kind == "pr-merge"),
                     None)
    if merge is not None:  # never `approve`: "always", a session answer or YOLO would let later merges through
        return {"action": "block", "message": "Merging is the user's decision. Ask them to run `/foreman merge %s`."
                % _merge_target(merge.args)}
    if any(a.kind == "hooks-config" for a in first):
        return {"action": "block", "message": "Foreman blocked `git config core.hooksPath`: it switches the "
                "repository's git hooks off or elsewhere. Leave the hooks in place; if a hook fails, fix what it "
                "reports. If the repository's setup needs it, ask the user to run it."}
    actions = parse_actions(command, where(), located=bool(workdir))
    if not actions:
        return None
    unknown = [a for a in actions if _inside(a.cwd, _canon(_UNKNOWN_DIR))]
    if unknown:  # the command depends on a directory Foreman could not determine
        return {"action": "block", "message": "Foreman blocked %s: it cannot tell which repository this runs in. "
                "Re-run it with `workdir` set to the repository, or as `git -C <repo> ...`."
                % _LABELS[unknown[0].kind]}
    what = ", ".join(dict.fromkeys(_LABELS[a.kind] for a in actions))
    combined = next((a for a in actions if a.preceded_by), None)
    if combined is not None:
        return {"action": "block", "message": "Foreman blocked %s: run %s as its own command (not after %s in the same "
                "line) so Foreman can inspect what it records." % (what, _LABELS[combined.kind], combined.preceded_by)}
    total = Outcome()
    for act in actions:
        try:
            o = evaluate(act, deadline)
        except Exception as e:
            o = Outcome(errors=["%s: %s" % (type(e).__name__, e)])
        total.findings += o.findings
        total.reasons += o.reasons
        total.notes += o.notes
        total.sarif_notes += o.sarif_notes
        total.state += o.state
        total.repos += o.repos
        total.errors += ["%s in %s: %s" % (_LABELS[act.kind], act.cwd, err) for err in o.errors]
    result = directive(what, total)
    _pipeline_gate(total, what, result, deadline)
    return result


def _pipeline_gate(outcome: Outcome, what: str, result: Optional[dict], deadline: float) -> None:
    """Put the gate's decision on the pipeline item of each repository's current branch. Never raises, and skips it
    when the hook's time is nearly spent."""
    if time.monotonic() > deadline - 2:
        return
    try:
        from . import pipeline
        blocking = [f for f in _dedupe(outcome.findings) if not f.allowed or not grants.is_granted(f.fingerprint)]
        if result and result.get("action") == "block":
            status = "fail"
            first = blocking[0] if blocking else None
            detail = ("%d blocker(s): %s" % (len(blocking), ", ".join(dict.fromkeys(f.rule for f in blocking)))
                      if blocking else _one(outcome.reasons[0] if outcome.reasons else "blocked"))
            event = "Gate blocked %s: %s" % (what, "%s in %s" % (first.message, first.location) if first
                                              else detail)
        elif outcome.errors:
            status, detail = "pending", "INCOMPLETE: %s" % _one(outcome.errors[0])
            event = "Gate could not inspect %s: %s" % (what, _one(outcome.errors[0]))
        else:
            status, detail, event = "pass", "CLEAN", "Gate passed %s" % what
        for root in dict.fromkeys(outcome.repos):
            pipeline.record_gate(pipeline.local_ref(root, deadline=deadline), status, detail, event)
    except Exception:
        logger.warning("foreman: cannot record the gate on the pipeline", exc_info=True)


def _one(text: str, limit: int = 160) -> str:
    return _short(str(text or ""), limit)


# ─── Writes to test files ────────────────────────────────────────────────────

def _new_marker_lines(old_text: str, new_text: str, new_file: bool = False, path: Optional[str] = None) -> list:
    """(line, next non-empty line) for each line of ``new_text`` with a skip marker that ``old_text`` did not already
    have. In a new file a conditional skip is legitimate."""
    def counts(kind):
        return kind == "skip" or (kind == "conditional" and not new_file)

    before = Counter(" ".join(l.split()) for l in (old_text or "").splitlines() if detector.skip_marker_at(l, path))
    # every place a reader may break a line (a lone "\r" ends a line for Python): what the write would add is judged
    # piece by piece, as ``_read`` already reads the old side
    lines = (new_text or "").splitlines()
    added = []
    for i, l in enumerate(lines):
        if counts(detector.skip_marker_at(l, path)):
            key = " ".join(l.split())
            if before[key] > 0:
                before[key] -= 1
            else:
                added.append((l.strip(), detector.next_nonempty(lines[i + 1:])))
    return added


def _read(path: str) -> str:
    try:
        if os.path.getsize(path) > _MAX_READ_BYTES:
            return ""
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


def _repo_relative(path: str) -> tuple:
    """(repository root or None, path relative to it with forward slashes)."""
    root = detector.find_repo(os.path.dirname(path) or ".")
    if root:
        try:
            # git reports the real path of the root (/private/var on macOS, a long name for a Windows 8.3 one), so
            # the directory of the file must be resolved too, or the "relative" path climbs out of the repository.
            real = os.path.join(os.path.realpath(os.path.dirname(path) or "."), os.path.basename(path))
            return root, os.path.relpath(real, os.path.realpath(root)).replace("\\", "/")
        except ValueError:
            pass
    return None, path.replace("\\", "/")


def _v4a_files(patch: str) -> list:
    """(path, old side, new side, is new file) per file of a V4A patch; each side keeps the context lines."""
    files, cur = [], None
    for line in detector.lines_of(patch):
        m = re.match(r"^\*\*\* (Update|Add) File:\s*(.+?)\s*$", line)
        if m:
            cur = [m.group(2), [], [], m.group(1) == "Add"]
            files.append(cur)
            continue
        if line.startswith("*** "):
            cur = None if not line.startswith("*** Move to:") else cur
            continue
        if cur is None or line.startswith("@@"):
            continue
        if line.startswith("+"):
            cur[2].append(line[1:])
        elif line.startswith("-"):
            cur[1].append(line[1:])
        else:  # context
            cur[1].append(line[1:])
            cur[2].append(line[1:])
    return [(p, "\n".join(r), "\n".join(a), new) for p, r, a, new in files]


_SARIF_SUFFIXES = (".sarif", ".sarif.json")
_MAX_WALK_UP = 64
# (repository root, HEAD) -> the report paths the base's .foreman.json names. Resolving the base costs several git
# calls (remote, symbolic-ref, merge-base, show); HEAD changing (a commit, a checkout) drops the entry.
_SARIF_CACHE: dict = {}
_SARIF_CACHE_MAX = 32


def _config_mentions_sarif(directory: str) -> Optional[bool]:
    """Walking up from ``directory`` to the first directory that holds ``.git``: True when a ``.foreman.json`` on
    the way mentions ``sarif``, False when none does, None when no ``.git`` was found. No git calls."""
    d = os.path.abspath(directory)
    for _ in range(_MAX_WALK_UP):
        config = os.path.join(d, detector.CONFIG_FILE)
        if os.path.isfile(config) and "sarif" in _read(config).lower():
            return True
        if os.path.exists(os.path.join(d, ".git")):
            return False
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent
    return None


def _may_be_sarif_target(paths: list, task_id: str = "") -> bool:
    """A git-free prefilter: a written path can be a gated SARIF report only when it looks like one, or when the
    repository around it has a .foreman.json that mentions ``sarif``. A relative path is tried against every
    candidate session directory (found without git); when none settles it, the full check runs."""
    if any(p.lower().endswith(_SARIF_SUFFIXES) for p in paths):
        return True
    bases = None
    for path in paths:
        full = os.path.expanduser(path)
        if os.path.isabs(full):
            dirs = [os.path.dirname(full)]
        else:
            if bases is None:
                bases = [d for d, _how in cwd_candidates(task_id)]
            dirs = [os.path.dirname(os.path.join(b, full)) for b in bases]
            if not dirs:
                return True  # no candidate directory to look in without git: run the full check
        if any(_config_mentions_sarif(d) for d in dirs):  # None (no .git above it): not in a repository
            return True
    return False


def _sarif_reports(repo: Repo) -> list:
    head = repo.try_git("rev-parse", "--verify", "-q", "HEAD^{commit}") or ""
    key = (os.path.normcase(repo.root), head)
    if key not in _SARIF_CACHE:
        if len(_SARIF_CACHE) >= _SARIF_CACHE_MAX:
            _SARIF_CACHE.clear()
        _SARIF_CACHE[key] = detector.sarif_paths_at_base(repo)
    return _SARIF_CACHE[key]


def _sarif_write_guard(paths: list, task_id: str = "") -> Optional[dict]:
    """Block a write to a report that the base's .foreman.json names under ``sarif``: emptying it (``runs: []`` is a
    valid clean scan) or adding a suppression would rig the gate. The scanner regenerates it; the agent does not edit
    it."""
    paths = [p for p in paths if isinstance(p, str) and p]
    if not paths or not _may_be_sarif_target(paths, task_id):
        return None  # the common case: no git at all on an ordinary write
    deadline = time.monotonic() + HOOK_BUDGET_SECONDS
    cwd = None
    for path in paths:
        cwd = cwd or session_cwd(task_id, deadline=deadline) or os.getcwd()
        root, rel = _repo_relative(_resolve(cwd, path))
        if not root:
            continue
        key = posixpath.normpath(rel)
        reports = _sarif_reports(Repo(root, deadline=deadline))
        fold = (lambda p: p.lower()) if os.name == "nt" else (lambda p: p)
        if any(fold(r) == fold(key) for r in reports):
            return {"action": "block", "message": "Foreman blocked this write: %s is a SARIF report that %s names as a "
                    "gate. Run the scanner again to regenerate it; do not edit it." % (rel, detector.CONFIG_FILE)}
    return None


def gate_write(tool_name: str, args: dict, task_id: str = "") -> Optional[dict]:
    edits = []  # (path, old text or None to read it, new text or None to build it, new file or None to check)
    if _is_store_path(args.get("path")):
        return _store_guard()
    targets = [args.get("path")]
    if tool_name != "write_file" and isinstance(args.get("patch"), str):
        targets += [p for p, _old, _new, _is_new in _v4a_files(args["patch"])]
    guard = _sarif_write_guard(targets, task_id)
    if guard:
        return guard
    if tool_name == "write_file":
        path, content = args.get("path"), args.get("content")
        if isinstance(path, str) and isinstance(content, str) and detector.any_skip_marker(content, path):
            edits.append((path, None, content, None))
    else:
        patch = args.get("patch")
        if isinstance(patch, str) and (args.get("mode") == "patch" or not args.get("old_string")):
            if _names_store(patch):
                return _store_guard()
            edits += [(p, old, new, is_new) for p, old, new, is_new in _v4a_files(patch)
                      if detector.any_skip_marker(new, p)]
        new = args.get("new_string")
        if isinstance(args.get("path"), str) and isinstance(new, str) and detector.any_skip_marker(new, args["path"]):
            edits.append((args["path"], ("replace", args.get("old_string") or "", bool(args.get("replace_all"))),
                          new, False))
    if not edits:
        return None
    cwd = session_cwd(task_id) or os.getcwd()  # only to resolve a relative path; Foreman then finds its repository
    findings, root = [], None
    for path, old, new, is_new in edits:
        full = _resolve(cwd, path)
        root, rel = _repo_relative(full)
        if not detector.is_test_path(rel):
            continue
        if is_new is None:
            is_new = not os.path.exists(full)
        if isinstance(old, tuple):  # patch replace: rebuild the file as it will be, to know the test that follows
            _kind, old_string, replace_all = old
            current = _read(full)
            if old_string and old_string in current:
                old, new = current, current.replace(old_string, new, -1 if replace_all else 1)
            else:
                old = old_string
        elif old is None:
            old = _read(full)
        for line, following in _new_marker_lines(old, new, new_file=is_new, path=rel):
            findings.append(detector.finding("test-skipped", rel, 0, allowed=MARKER in line, content=line,
                                             following=following))
    blocking, waiting = split_marked(findings, root or "")
    if not (blocking or waiting):
        return None
    parts = ["Foreman blocked this %s: it switches off a test." % tool_name, _list(blocking + waiting)]
    if waiting:
        parts.append(_ASK_USER)
    if root:
        try:
            from . import pipeline
            first = (blocking + waiting)[0]
            pipeline.record_gate(pipeline.local_ref(root), "fail", "%d blocker(s): test-skipped"
                                 % len(blocking + waiting), "Gate blocked a write: test skipped in %s"
                                 % first.location)
        except Exception:
            logger.warning("foreman: cannot record the write on the pipeline", exc_info=True)
    return {"action": "block", "message": "\n".join(parts)}


# ─── pre_verify ──────────────────────────────────────────────────────────────

def on_pre_verify(coding: bool = False, attempt: int = 0, changed_paths=None, session_id: str = "",
                  **kwargs) -> Optional[dict]:
    """The deterministic gate first (one nudge per turn, as always); with ``auto_review: finish`` and a CLEAN gate,
    the review loop (``finish.step``), which only reads stored reviews: the model runs in the tool, never here.
    Inside it nothing is sent anywhere: a notification is queued and sent from the next /foreman command or tool."""
    try:
        if not coding or turned_off():
            return None
        from . import pipeline
        with pipeline.hook_context():
            return _pre_verify(attempt, changed_paths, session_id)
    except Exception:
        logger.warning("foreman: pre_verify failed", exc_info=True)
        return None


def _pre_verify(attempt, changed_paths, session_id) -> Optional[dict]:
    try:
        attempt = attempt if isinstance(attempt, int) else 0
        sid = session_id if isinstance(session_id, str) else ""
        from . import pipeline
        finish_level = pipeline.level() == "finish"
        if attempt and not finish_level:
            return None
        if finish_level and not attempt:
            pipeline.nudge_clear("turn:%s|" % sid)  # a new turn: the last turn's nudge marks do not carry over
        deadline = time.monotonic() + HOOK_BUDGET_SECONDS
        roots, blockers = _scan_changed(changed_paths or [], deadline, sid)
        _pipeline_verify(roots, blockers, deadline)
        if blockers:
            return None if attempt else _blockers_directive(roots, blockers)
        if not roots or not finish_level:
            return None
        from . import finish
        return finish.step(roots[0], sid, attempt, deadline)
    except Exception:
        logger.warning("foreman: pre_verify failed", exc_info=True)
        return None


def _pipeline_verify(roots: list, blockers: list, deadline: float) -> None:
    """The end-of-turn scan on the pipeline: the gate fails with the blockers, else passes."""
    if time.monotonic() > deadline - 2:
        return
    try:
        from . import pipeline
        for root in roots:
            mine = [f for r, f in blockers if r == root]
            if mine:
                pipeline.record_gate(pipeline.local_ref(root, deadline=deadline), "fail",
                                     "%d blocker(s): %s" % (len(mine), ", ".join(dict.fromkeys(f.rule for f in mine))),
                                     "Gate asked the agent to undo: %s in %s" % (mine[0].message, mine[0].location))
            else:
                pipeline.record_gate(pipeline.local_ref(root, deadline=deadline), "pass", "CLEAN",
                                     "Gate passed the agent's changes")
    except Exception:
        logger.warning("foreman: cannot record the end-of-turn scan on the pipeline", exc_info=True)


def verify_worktrees(changed_paths: list, budget: float = HOOK_BUDGET_SECONDS, session_id: str = "") -> Optional[dict]:
    deadline = time.monotonic() + budget
    roots, blockers = _scan_changed(changed_paths, deadline, session_id)
    return _blockers_directive(roots, blockers)


def _scan_changed(changed_paths: list, deadline: float, session_id: str = "") -> tuple:
    """(repository roots of the changed paths, at most 3; [(root, blocking finding)] of their uncommitted changes)."""
    cwd = session_cwd(session_id) or os.getcwd()
    roots = []
    for p in list(changed_paths)[:50]:
        if not isinstance(p, str):
            continue
        path = _resolve(cwd, p)
        try:
            root = detector.find_repo(os.path.dirname(path), deadline=deadline)
        except GitError:
            break
        # A file git ignores is not part of any change (another plugin's scratch data inside a Hermes home that is
        # itself a repository, found in a real session): it must not pull that repository's whole worktree in.
        # (`check-ignore` never reports a tracked file, so a tracked test inside an ignored folder is still scanned.)
        if root and root not in roots and \
                Repo(root, deadline=deadline).try_git("check-ignore", "-q", "--", path) is not None:
            continue
        if root and root not in roots:
            roots.append(root)
        if len(roots) >= 3:
            break
    blockers = []
    for root in roots:
        try:
            report = detector.scan_worktree(Repo(root, deadline=deadline))
        except GitError:
            continue
        blockers += [(root, f) for f in report.blockers]
    return roots, blockers


def _blockers_directive(roots: list, blockers: list) -> Optional[dict]:
    if not blockers:
        return None
    many = len(roots) > 1
    lines = []
    for root, f in blockers[:MAX_LISTED]:
        where = os.path.join(root, f.location) if many else f.location
        lines.append("- [%s] %s — %s\n  Fix: %s" % (f.rule, where, f.message, f.fix))
    if len(blockers) > MAX_LISTED:
        lines.append("- ... and %d more" % (len(blockers) - MAX_LISTED))
    return {"action": "continue", "message":
            "Foreman: undo these before you finish, or the commit will be blocked (if you did not make one of them, "
            "tell the user instead):\n" + "\n".join(lines)}
