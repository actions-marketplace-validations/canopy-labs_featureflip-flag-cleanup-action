"""Whether a C# checkout still reads a flag's key once the run has rewritten it.

The test-double pass deletes a stub of the KEPT value (``features.IsEnabled("k")
.Returns(true)``) from a test it keeps, on the strength of the fold: once every
read of the key is gone, nothing asks the double for it. A read the run leaves
still asks. An attribute it does not know as an accessor
(``[RequireFeature("k")]``, whose ``Check(f) => f.IsEnabled(Key)`` the test
calls), a member that forwards the key, a call the engine did not fold, a
Razor view: without the stub the double would answer its default, not the kept
value. So when one is left, the stub is kept instead, answering the kept value
(``mock_stubs.PINNED_STUB``): whoever reaches the double then gets what the fold
gives every read it took, and which code reaches which double never needs to
be known.

The question is asked of the rewritten checkout, of every C# file,
``.cshtml`` view and ``.razor`` component in it, wherever it is. Does anything
there still spell the key? A string that may
hand it on (:func:`_string_spells`), a name that holds it (a string constant of its value, or an enum member named
it), or ``nameof`` of a name spelled like it counts, wherever it is, except a
comment and the declaration of such a name. A key spelled like an identifier
(``NewCheckout``) is not read by a type or member that only shares the
spelling. Razor files are read as text: a quoted key, a ``nameof`` of it, or a
name holding it. A file that cannot be read counts, and so does one that does
not parse when its text spells the key. The answer errs toward "a read
survives": the cost is a stub kept, where the other answer costs a pull
request whose kept tests fail.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path

from tree_sitter import Node

from flag_cleanup import source_index

#: Every string literal node type of the grammar.
_STRINGS = frozenset(
    {"string_literal", "verbatim_string_literal", "raw_string_literal", "interpolated_string_expression"}
)
#: Files that may hold C# the parse here does not read (Razor), counted on their text.
_TEXT_ONLY = (".cshtml", ".razor")


def _walk(node: Node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children))


def _spelled(flag_key: str) -> re.Pattern[str]:
    """The key as a whole token of a string: not part of a longer key."""
    return re.compile(rf"(?<![\w-]){re.escape(flag_key)}(?![\w-])")


def _quoted(flag_key: str) -> re.Pattern[str]:
    """The key between quotes, escaped or not: the whole literal, or a key of
    a JSON or configuration text held in one."""
    return re.compile(rf"""\\?["'`]{re.escape(flag_key)}\\?["'`]""")


def _string_spells(literal: str, key: re.Pattern[str], quoted: re.Pattern[str]) -> bool:
    """Whether a string literal (its delimiters included) may hand the key to
    something: it is the key, holds it quoted, or holds it as a segment of a
    text with no whitespace (``"FeatureManagement:k"``, a path, a built key).
    A sentence that names it (``"Failed to load k"``) is a message: no key
    holds whitespace, so no read is given one whole."""
    if quoted.search(literal):
        return True
    return key.search(literal) is not None and not re.search(r"\s", literal)


def _names(texts: Iterable[str], flag_key: str) -> frozenset[str]:
    """The names that hold the key: each string constant of that value, and
    the key itself when an enum member is named it. A type or member that only
    happens to share the key's spelling holds nothing (``nameof`` aside, see
    :func:`_first_in`)."""
    from flag_cleanup import key_const, wrapper_csharp

    names: set[str] = set()
    member = re.compile(rf"\benum\b[\s\S]*\b{re.escape(flag_key)}\b") if re.fullmatch(r"[A-Za-z_]\w*", flag_key) else None
    for text in texts:
        quoted = f'"{flag_key}"' in text
        enumerated = member is not None and member.search(text) is not None
        if not quoted and not enumerated:
            continue
        root = wrapper_csharp.parse(text)
        data = text.encode("utf-8")
        if quoted:
            names.update(k.name for k in key_const.key_consts(root, data, "csharp", flag_key))
        if enumerated and any(
            node.type == "enum_member_declaration"
            and node.child_by_field_name("name") is not None
            and node.child_by_field_name("name").text.decode("utf-8", "replace") == flag_key
            for node in _walk(root)
        ):
            names.add(flag_key)
    return frozenset(names)


def _in_nameof(node: Node) -> bool:
    ancestor = node.parent
    while ancestor is not None and ancestor.type not in ("method_declaration", "class_declaration", "compilation_unit"):
        if ancestor.type == "invocation_expression":
            function = ancestor.child_by_field_name("function")
            if function is not None and function.text.decode("utf-8", "replace") == "nameof":
                return True
        ancestor = ancestor.parent
    return False


def _declares(node: Node, names: frozenset[str]) -> bool:
    """Whether ``node`` (a string or a name) is part of the declaration of a
    name that holds the key: the name itself, or its initializer."""
    parent = node.parent
    if parent is None:
        return False
    if node.type == "identifier" and parent.type in ("variable_declarator", "enum_member_declaration"):
        return parent.child_by_field_name("name") is not None and parent.child_by_field_name("name").id == node.id
    ancestor = parent
    while ancestor is not None and ancestor.type in ("equals_value_clause", "parenthesized_expression"):
        ancestor = ancestor.parent
    if ancestor is None or ancestor.type not in ("variable_declarator", "enum_member_declaration"):
        return False
    name = ancestor.child_by_field_name("name")
    return name is not None and name.text.decode("utf-8", "replace") in names


def _text_pattern(flag_key: str, names: frozenset[str]) -> re.Pattern[str]:
    """What spells the key in text the parse here does not read (Razor, or
    what a parse lost): a key that is no identifier anywhere it stands
    whole; one that is, only quoted or under ``nameof``; and a name holding
    it as a word."""
    key = re.escape(flag_key)
    if re.fullmatch(r"[A-Za-z_]\w*", flag_key):
        parts = [rf"[\"'`]{key}[\"'`]", rf"\bnameof\s*\([^)]*\b{key}\s*\)"]
    else:
        parts = [rf"(?<![\w-]){key}(?![\w-])"]
    if names:
        parts.append(r"(?<![\w$@])(?:" + "|".join(re.escape(n) for n in sorted(names)) + r")(?!\w)")
    return re.compile("|".join(parts))


def _first_in(text: str, flag_key: str, names: frozenset[str], loose: re.Pattern[str]) -> int | None:
    """The 0-based line of the first mention of the key in the C# ``text``
    that is no comment and no declaration of a name holding it."""
    from flag_cleanup import wrapper_csharp

    root = wrapper_csharp.parse(text)
    data = text.encode("utf-8")
    key = _spelled(flag_key)
    quoted = _quoted(flag_key)
    for node in _walk(root):
        if node.type in _STRINGS:
            spelled = data[node.start_byte : node.end_byte].decode("utf-8", "replace")
            if _string_spells(spelled, key, quoted) and not _declares(node, names):
                return node.start_point[0]
            continue
        if node.type != "identifier":
            continue
        spelled = node.text.decode("utf-8", "replace")
        if spelled in names and not _declares(node, names):
            return node.start_point[0]
        if spelled == flag_key and _in_nameof(node):
            # `nameof(Owner.Key)` is the key's text whatever declares it.
            return node.start_point[0]
    if root.has_error:
        # Text the parse lost may spell it: counted unless every spelling is
        # in a line the parse read as something else.
        for number, line in enumerate(text.splitlines()):
            if loose.search(line) and not line.lstrip().startswith("//"):
                return number
    return None


def first(repo_dir: str, flag_key: str, before: Iterable[str] = ()) -> str | None:
    """``path:line `text``` of the first place the checkout of ``repo_dir``
    still spells ``flag_key`` (see the module docstring), or ``None``.

    ``before`` are texts the run rewrote, as they were: a name the run
    deleted the declaration of may still be spelled elsewhere."""
    root = source_index.checkout_root(repo_dir)
    listed = source_index.files(root, (".cs", *_TEXT_ONLY), with_ignored=True)
    texts: dict[str, str | None] = {}
    for source in listed:
        try:
            texts[str(source.path)] = Path(source.path).read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            texts[str(source.path)] = None
    names = _names([t for t in (*texts.values(), *before) if t is not None], flag_key)
    loose = _text_pattern(flag_key, names)
    key = _spelled(flag_key)
    for path, text in sorted(texts.items()):
        relative = os.path.relpath(path, root)
        if text is None:
            return f"{relative} (unreadable)"
        if path.endswith(_TEXT_ONLY):
            line = next((i for i, l in enumerate(text.splitlines()) if loose.search(l)), None)
        elif key.search(text) or loose.search(text):
            line = _first_in(text, flag_key, names, loose)
        else:
            line = None
        if line is None:
            continue
        spelled = " ".join(text.splitlines()[line].split())
        return f"{relative}:{line + 1} `{spelled}`"
    return None
