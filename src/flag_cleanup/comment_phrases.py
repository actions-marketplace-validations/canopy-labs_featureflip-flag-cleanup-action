"""Cut a phrase that only points at the removed flag out of a comment that stays.

:mod:`flag_cleanup.comment_sentences` cuts a whole sentence that says nothing
but the flag. Three smaller shapes sit inside a sentence that also says
something true, and used to be listed for a person to reword::

    /** The caller decides whether to show the section (the `new-checkout` flag). */
    /** Does not check the `new-checkout` flag; it is driven by the plan alone. */
    // Like checkoutEnabled: an armed order keeps its settings.

The first is a parenthetical that holds the key and nothing else of substance;
the second a leading clause, before a ``;``, that only says the code does not
read the flag; the third a lead-in comparing with a name the run deleted. Each
is cut, and the sentence it opened is capitalised when it starts a sentence::

    /** The caller decides whether to show the section. */
    /** It is driven by the plan alone. */
    // An armed order keeps its settings.

Deliberately narrow, because a wrong cut deletes prose a reader needed and
nothing checks prose. A comment is touched only when ALL of these hold:

* it is on lines of its own, and no line of it is a tool directive;
* the parenthetical holds the key and words of :data:`_POINTER_WORDS` only
  (``the``, ``flag``, ``gate``, …), and follows a word it can be said of: not
  a pronoun it names the referent of (``it (the `k` flag)``), a verb it is the
  object of (``check (the `k` flag)``) or a preposition; and the comment does
  not describe a flag's state (``while the release flag is on``: no cut at all
  is made in such a comment, which a cut would leave standing as if true);
* the clause starts a sentence, names the key, and is a negated read
  (``does not check``, ``doesn't read``, ``never consults``, …) of the key and
  those words only, and a word follows the ``;``;
* the lead-in starts a sentence, is ``Like <name>:`` exactly, and ``<name>`` was
  declared in the file before the run and is spelled nowhere in it after;
* a word that is to open the sentence is capitalised only when it is plain
  English: never a name the file declares or imports, nor one called or read
  from (``render(``, ``flag.on``);
* afterwards the comment names neither the key nor a deleted name (one that is
  code-shaped, spelled whole, or in backticks: a deleted ``on`` is a word too
  common to count bare), brackets
  and quotes pair up in it, no line of it is left empty, and the file's code
  tokens come out exactly as they went in.

Anything else stays as it was and is listed as before.
"""

from __future__ import annotations

import re
from bisect import bisect_right

from tree_sitter import Node

from flag_cleanup import stale_comments
from flag_cleanup.comment_sentences import Reword, _balanced, _groups, _lines, _one_line
from flag_cleanup.stale_comments import _BOM, _code_tokens, _line_starts, _parse, is_directive_line

#: Words a parenthetical or a negated clause may hold beside the key: what a
#: reader calls a flag, and nothing that states a fact.
_POINTER_WORDS = frozenset("the a an this our its feature release flag gate toggle switch".split())
_WORD = re.compile(rb"[^\W\d_]+(?:'[^\W\d_]+)?")
_PARENTHETICAL = re.compile(rb"\(([^()\n]*)\)")
#: A negated read: the verb phrase of the clause.
_NEGATED_READ = re.compile(
    rb"(?:does\s+not|doesn't|do\s+not|don't|never|is\s+not|isn't)\s+"
    rb"(?:check|checks|read|reads|consult|consults|use|uses|look\s+at|looks\s+at|depend\s+on|depends\s+on"
    rb"|gated\s+on|gated\s+by|behind)\b",
    re.IGNORECASE,
)
_CLAUSE = re.compile(rb"([^;\n]*);[ \t]+")
#: Words a parenthetical cannot follow: a pronoun (it would name its
#: referent), a verb of reading (it would be the object) and a preposition or
#: article (it would complete the phrase).
_NOT_BEFORE = frozenset(
    """it its this that these those them they one ones which what who whom
    check checks checked checking read reads reading consult consults consulted consulting use uses used using
    look looks looked looking depend depends depended depending gate gates gated gating behind
    at on by of to for with from in into onto about under over via per than as is are was were be been being
    the a an and or nor not no""".split()
)
_LIKE = re.compile(rb"Like[ \t]+(`?)([A-Za-z_$][\w$]*)\1[ \t]*:[ \t]+")
#: The word a cut sentence now opens on, to capitalise: a plain lowercase word.
_OPENING = re.compile(rb"([a-z])[a-z']*(?=[\s,.;:!?]|$)")


def _only_pointer(text: bytes, names: re.Pattern[bytes]) -> bool:
    """Whether ``text`` names the key and says nothing else: once the key is
    taken out, only :data:`_POINTER_WORDS`, spaces, quotes and backticks."""
    if not names.search(text):
        return False
    rest = names.sub(b" ", text)
    rest = _WORD.sub(lambda m: b" " if m.group(0).decode("utf-8", "replace").lower() in _POINTER_WORDS else m.group(0), rest)
    return re.fullmatch(rb"[\s`'\"]*", rest) is not None


def _starts_sentence(joined: bytes, at: int) -> bool:
    """Whether a sentence starts at ``joined[at]``: the comment's start, or a
    ``.``, ``!`` or ``?`` (after closing brackets and quotes) and whitespace
    before it."""
    before = joined[:at]
    if not before.strip():
        return True
    return re.search(rb"[.!?][)\]\"'`]*\s+$", before) is not None


def _capitalised(joined: bytes, at: int, declared: frozenset[str] = frozenset()) -> bytes | None:
    """The first letter of the sentence that now starts at ``at``, upper-cased
    when it is a plain lowercase word; as it is when it already opens a
    sentence (a capital, a backtick, a quote); ``None`` otherwise, and for a
    word that is code: one the file ``declared`` (or imports), or one called
    or read from (``render(``, ``flag.on``)."""
    word = re.match(rb"[A-Za-z_$][\w$]*", joined[at:])
    if word is not None:
        after = joined[at + word.end() : at + word.end() + 2]
        if word.group(0).decode("utf-8", "replace") in declared or after[:1] == b"(" or re.match(rb"\.[A-Za-z_$]", after):
            return None
    opening = _OPENING.match(joined, at)
    if opening is not None:
        return opening.group(1).upper()
    if re.match(rb"[A-Z`'\"(\[]", joined[at : at + 1]):
        return joined[at : at + 1]
    return None


def _parentheticals(joined: bytes, names: re.Pattern[bytes]) -> list[tuple[int, int, bytes]] | None:
    """The edits that cut each parenthetical holding only the key, as
    ``(start, end, replacement)`` spans of ``joined``; ``None`` when one that
    names the key cannot be cut cleanly."""
    edits = []
    for match in _PARENTHETICAL.finditer(joined):
        start, end = match.span()
        if not _only_pointer(match.group(1), names) or joined[start - 1 : start] == b"\n":
            continue  # another parenthetical, or one opening a line (below)
        spaces = len(joined[:start]) - len(joined[:start].rstrip(b" \t"))
        head = joined[: start - spaces]
        if not spaces or not head.strip() or not re.search(rb"[\w`'\")\]]$", head) or _after_function_word(head):
            return None  # nothing it was said of, glued to a word, or the object of one
        if not re.match(rb"(?:[.,;:!?]|\s|$)", joined[end : end + 1]):
            return None
        # ``section (the `k` flag).`` -> ``section.``
        edits.append((start - spaces, end, b""))
    return edits


def _after_function_word(head: bytes) -> bool:
    """Whether ``head`` ends on a word a parenthetical cannot follow
    (:data:`_NOT_BEFORE`): ``Does not check (the `k` flag)``, ``reads it (the
    `k` flag)``. Cut there, the sentence loses what it was about."""
    last = re.search(rb"([^\W\d_]+)[`'\"]*$", head.rstrip())
    return last is not None and last.group(1).decode("utf-8", "replace").lower() in _NOT_BEFORE


def _line_start_parentheticals(joined: bytes, names: re.Pattern[bytes]) -> list[tuple[int, int, bytes]] | None:
    """A parenthetical that opens a line of the comment, with the text it was
    said of ending the line above: ``…the section\\n(the `k` flag). Typing…``.
    The punctuation after it moves up to end the line above."""
    edits = []
    for match in _PARENTHETICAL.finditer(joined):
        start, end = match.span()
        if start == 0 or joined[start - 1 : start] != b"\n":
            continue
        if not _only_pointer(match.group(1), names):
            continue
        head = joined[: start - 1]
        if not head.strip() or not re.search(rb"[\w`'\")\]]$", head) or _after_function_word(head):
            return None
        punctuation = re.match(rb"[.,;:!?]?", joined[end:]).group(0)
        rest = end + len(punctuation)
        spaces = re.match(rb"[ \t]*", joined[rest:]).group(0)
        if not joined[rest + len(spaces) :].split(b"\n", 1)[0].strip():
            return None  # it was the whole line: what would the line hold?
        # Delete the line break, the parenthetical, its punctuation and the
        # spaces after it, and put the punctuation and the line break back.
        edits.append((start - 1, rest + len(spaces), punctuation + b"\n"))
    return edits


def _negated_clauses(
    joined: bytes, names: re.Pattern[bytes], declared: frozenset[str] = frozenset()
) -> list[tuple[int, int, bytes]] | None:
    """The edits that cut each leading clause that only says the flag is not
    read: ``Does not check the `k` flag; it is driven by …`` -> ``It is driven
    by …``."""
    edits = []
    for read in _NEGATED_READ.finditer(joined):
        clause = _CLAUSE.match(joined, read.start())
        if clause is None or not names.search(clause.group(1)):
            continue
        if not _starts_sentence(joined, read.start()):
            continue
        tail = joined[read.end() : read.start() + len(clause.group(1))]
        if not _only_pointer(tail, names):
            continue
        after = clause.end()
        letter = _capitalised(joined, after, declared)
        if letter is None:
            return None
        edits.append((read.start(), after, b""))
        if letter != joined[after : after + 1]:
            edits.append((after, after + 1, letter))
    return edits


def _like_lead_ins(
    joined: bytes, deleted: frozenset[str], declared: frozenset[str] = frozenset()
) -> list[tuple[int, int, bytes]] | None:
    """The edits that cut a ``Like <name>:`` lead-in whose name the run deleted."""
    edits = []
    for lead in _LIKE.finditer(joined):
        if lead.group(2).decode("utf-8", "replace") not in deleted or not _starts_sentence(joined, lead.start()):
            continue
        letter = _capitalised(joined, lead.end(), declared)
        if letter is None:
            return None
        edits.append((lead.start(), lead.end(), b""))
        if letter != joined[lead.end() : lead.end() + 1]:
            edits.append((lead.end(), lead.end() + 1, letter))
    return edits


def _spells(text: bytes, name: str) -> bool:
    """Whether ``text`` spells the deleted ``name`` as a name: whole and
    code-shaped, or in backticks. A plain word (a deleted local ``on``) is
    English everywhere else in prose, so it does not count bare."""
    encoded = re.escape(name.encode())
    if stale_comments._code_shaped(name) and re.search(rb"(?<![\w$])" + encoded + rb"(?![\w$])", text):
        return True
    return re.search(rb"`" + encoded + rb"(?![\w$])", text) is not None


def _plan_group(
    group: list[Node],
    data: bytes,
    starts: list[int],
    line_of,
    names: re.Pattern[bytes],
    deleted: frozenset[str],
    declared: frozenset[str] = frozenset(),
):
    """``(start, end, new bytes, before, after, lines removed, raw, changed)``
    for a comment group, or ``None`` when it is not cut."""
    lines = _lines(group, data, starts, line_of)
    if lines is None:
        return None
    contents = [data[ln.cs : ln.ce] for ln in lines]
    joined = b"\n".join(contents)
    led = {m.group(2).decode("utf-8", "replace") for m in _LIKE.finditer(joined)} & deleted
    deleted_spelled = [n for n in deleted if _spells(joined, n)]
    if not names.search(joined) and not led:
        return None
    # A comment about the flag's state: any cut would leave "while the release
    # flag is on" standing as if still true, and settled (the flag-state
    # report would no longer name it). It stays, listed there.
    if stale_comments.FLAG_STATE.search(joined.decode("utf-8", "replace")):
        return None
    for ln, content in zip(lines, contents):
        if is_directive_line(data[ln.start : ln.end], content.decode("utf-8", "replace")):
            return None
    edits: list[tuple[int, int, bytes]] = []
    for finder in (
        lambda: _parentheticals(joined, names),
        lambda: _line_start_parentheticals(joined, names),
        lambda: _negated_clauses(joined, names, declared),
        lambda: _like_lead_ins(joined, deleted, declared),
    ):
        found = finder()
        if found is None:
            return None
        edits += found
    if not edits:
        return None
    edits.sort()
    if any(a[1] > b[0] for a, b in zip(edits, edits[1:])):
        return None
    for start, end, _new in edits:
        if not _balanced(joined[start:end]):
            return None
    out, at = bytearray(), 0
    for start, end, new in edits:
        out += joined[at:start] + new
        at = end
    out += joined[at:]
    result = bytes(out)
    if (
        names.search(result)
        or any(_spells(result, n) for n in deleted_spelled)
        or any(re.search(rb"(?<![\w$])" + re.escape(n.encode()) + rb"(?![\w$])", result) for n in led)
    ):
        return None  # the comment still points at what went: it stays listed
    new_contents = result.split(b"\n")
    if len(new_contents) != len(contents) or not _balanced(result):
        return None
    if any(not new.strip() and old.strip() for old, new in zip(contents, new_contents)):
        return None
    rebuilt = bytearray()
    changed = []
    for ln, old, new in zip(lines, contents, new_contents):
        if new == old:
            rebuilt += data[ln.start : ln.end] + ln.eol
            continue
        new = new.rstrip(b" \t")
        changed.append(new.decode("utf-8", "replace").strip())
        tail = data[ln.ce : ln.end]
        rebuilt += data[ln.start : ln.cs] + new + tail + ln.eol
    if not lines[-1].eol and rebuilt.endswith(b"\n"):
        rebuilt = rebuilt[: -len(b"\r\n" if rebuilt.endswith(b"\r\n") else b"\n")]
    raw = tuple(data[ln.start : ln.end].decode("utf-8", "replace").strip() for ln in lines)
    return lines[0].start, lines[-1].end + len(lines[-1].eol), bytes(rebuilt), _one_line(contents), _one_line(
        new_contents
    ), raw, changed


def deleted_names(original: str, current: str, grammar: str) -> frozenset[str]:
    """The names ``original`` declared that ``current`` spells nowhere in its
    code: what the run deleted."""
    try:
        before = _parse(original.removeprefix(_BOM).encode("utf-8"), grammar)
        after = _parse(current.removeprefix(_BOM).encode("utf-8"), grammar)
    except Exception:  # noqa: BLE001 - an unparsable file names nothing
        return frozenset()
    spelled = {text.decode("utf-8", "replace") for kind, text in _code_tokens(after) if "identifier" in kind}
    return frozenset(stale_comments._declared_in(before) - spelled)


def cut(
    source: str, grammar: str, names: re.Pattern[bytes], deleted: frozenset[str] = frozenset()
) -> tuple[str, list[Reword], set[str]]:
    """``source`` with each phrase that only pointed at the removed flag cut
    out of its comments; the rewords; and the text of each line a cut
    changed, so the flag-state report does not read it again."""
    bom = source.startswith(_BOM)
    data = source[1:].encode("utf-8") if bom else source.encode("utf-8")
    if not names.search(data) and not any(n.encode() in data for n in deleted):
        return source, [], set()
    root = _parse(data, grammar)
    starts = _line_starts(data)

    def line_of(offset: int) -> int:
        return bisect_right(starts, offset) - 1

    declared = frozenset(stale_comments._declared_in(root))
    planned = []
    for group in _groups(root, data, starts, line_of):
        found = _plan_group(group, data, starts, line_of, names, deleted, declared)
        if found is not None:
            planned.append((*found, line_of(found[0])))
    if not planned:
        return source, [], set()
    out, at = bytearray(), 0
    for start, end, replacement, *_ in planned:
        out += data[at:start] + replacement
        at = end
    out += data[at:]
    after = bytes(out)
    try:
        if _code_tokens(_parse(after, grammar)) != _code_tokens(root):
            return source, [], set()
    except UnicodeDecodeError:
        return source, [], set()
    rewords = [Reword(row + 1, before, now, raw) for _s, _e, _r, before, now, raw, _changed, row in planned]
    changed = {text for *_rest, lines, _row in planned for text in lines}
    text = after.decode("utf-8")
    return (_BOM + text if bom else text), rewords, changed


__all__ = ["cut", "deleted_names"]
