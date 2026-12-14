"""One section per file in a flag's reported diff.

Each language pass reports the files it changed as a unified diff, and a
flag's diff is those reports in the order the passes ran. When two passes
change the same file (one rewrites a read of a key constant, another tidies a
comment naming the key), the file appears twice, and the second section
starts from what the first left. Applied in order the sections still give the
final file, but the reviewer reads one change split across two places, and a
tool that applies the diff as a patch sees one file patched twice.

:func:`fold` replaces every file that appears more than once with a single
section, taking the file as the snapshot captured it before the first pass to
the file on disk after the last. A file that appears once keeps its section
as the pass wrote it.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

_HUNK = re.compile(r"@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
_LINE = re.compile(r"[^\n]*\n|[^\n]+\Z")


class _Unparsed(ValueError):
    pass


def sections(diff: str) -> list[tuple[str, str]]:
    """``diff`` as ``(path, section)`` pairs, ``path`` from its ``--- a/``
    header. Lines are split on ``\\n`` alone, as the diff was written: a
    content line may hold a form feed or a line separator.

    Hunks are read by their line counts, so a removed line that reads
    ``-- a/x`` is content, never a header.
    """
    lines = _LINE.findall(diff)
    found: list[tuple[str, str]] = []
    i = 0
    while i < len(lines):
        if not (lines[i].startswith("--- a/") and i + 1 < len(lines) and lines[i + 1].startswith("+++ ")):
            raise _Unparsed(lines[i])
        start = i
        path = lines[i][len("--- a/"):].rstrip("\n")
        i += 2
        while i < len(lines) and lines[i].startswith("@@"):
            match = _HUNK.match(lines[i])
            if match is None:
                raise _Unparsed(lines[i])
            old = 1 if match.group(1) is None else int(match.group(1))
            new = 1 if match.group(2) is None else int(match.group(2))
            i += 1
            while old > 0 or new > 0:
                if i >= len(lines):
                    raise _Unparsed("a hunk shorter than its header")
                mark = lines[i][:1]
                if mark == " ":
                    old, new = old - 1, new - 1
                elif mark == "-":
                    old -= 1
                elif mark == "+":
                    new -= 1
                elif mark != "\\":
                    raise _Unparsed(lines[i])
                i += 1
            while i < len(lines) and lines[i].startswith("\\"):
                i += 1
        found.append((path, "".join(lines[start:i])))
    return found


def fold(parts: Sequence[str], render: Callable[[str], str | None]) -> str:
    """``parts`` joined, with one section for each file.

    ``render(path)`` gives a repeated file's one section, from before the
    first pass to after the last (an empty string when the passes cancelled
    out), or ``None`` when it cannot tell, in which case the file keeps every
    section it had. A part that does not read as a diff leaves the whole
    result as the parts joined: never a diff that drops a change.
    """
    try:
        found = [section for part in parts for section in sections(part)]
    except _Unparsed:
        return "".join(parts)
    seen: dict[str, int] = {}
    for path, _text in found:
        seen[path] = seen.get(path, 0) + 1
    out: list[str] = []
    done: set[str] = set()
    for path, text in found:
        if seen[path] == 1:
            out.append(text)
            continue
        if path in done:
            continue
        done.add(path)
        folded = render(path)
        out.append(folded if folded is not None else "".join(t for p, t in found if p == path))
    return "".join(out)
