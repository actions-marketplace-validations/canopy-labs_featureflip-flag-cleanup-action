"""Go: testify stubs and call assertions that name a flag read in a string.

testify spells a stub of a mocked method as ``m.On("IsEnabled", ctx, KEY).Return(v)``
and an assertion about its calls as ``m.AssertCalled(t, "IsEnabled", ctx, KEY)``. No
rule folds either (the method is a string), so the test-double pass
(:mod:`flag_cleanup.mock_stubs`) resolves the stubs it can decide, and this module
says two things about the rest:

* :func:`is_mock`: whether the receiver is a testify mock at all. ``On`` is a common
  method name (an event bus, a router), and only a value whose static type embeds
  testify's ``mock.Mock`` records a stub with it;
* :func:`left`: the stubs and assertions of the flag's read still in a test file
  once that pass is done. Each one describes a read the removal takes away: a stub
  left would expect a call no code makes any more (or answer the removed value to
  a helper's caller), an assertion would count calls that are gone. The run
  refuses the flag at them.
"""

from __future__ import annotations

import re
from pathlib import Path

from tree_sitter import Node

from flag_cleanup import cross_file_keys, rule_synthesis, source_index, syntax

#: The testify assertions about a mocked method's calls; the method name is their second argument.
_ASSERTIONS = frozenset({"AssertCalled", "AssertNotCalled", "AssertNumberOfCalls"})


def _text(node: Node) -> str:
    return node.text.decode("utf-8", "replace") if node.text is not None else ""


def _profile(repo_dir: str):
    from flag_cleanup import go_scope

    root = source_index.checkout_root(repo_dir)
    memo = source_index.transform_memo("go_testify.profiles")
    if memo is None:
        return go_scope.KeyProfile(root)
    if root not in memo:
        memo[root] = go_scope.KeyProfile(root)
    return memo[root]


def is_mock(receiver: Node, path: str, source: str, repo_dir: str | None) -> bool:
    """Whether ``receiver`` (a node of ``source``, the text of ``path``) is a value whose
    static type embeds testify's ``mock.Mock`` (:meth:`go_scope.KeyProfile.testify_mock`)."""
    if repo_dir is None:
        return False
    profile = _profile(repo_dir)
    file = profile.packages._parse(Path(path).resolve(), source)
    try:
        return profile.testify_mock(receiver, file)
    except RecursionError:
        return False


def method_call(call: Node) -> tuple[Node, str, list[Node]] | None:
    """``(receiver, method, arguments)`` of ``r.On("Name", …)`` or ``r.AssertCalled(t,
    "Name", …)``, the arguments after the name; None for any other call."""
    if call.type != "call_expression":
        return None
    function = call.child_by_field_name("function")
    arguments = call.child_by_field_name("arguments")
    if function is None or function.type != "selector_expression" or arguments is None:
        return None
    field = function.child_by_field_name("field")
    receiver = function.child_by_field_name("operand")
    if field is None or receiver is None:
        return None
    items = [c for c in arguments.named_children if c.type != "comment"]
    at = 0 if _text(field) == "On" else 1 if _text(field) in _ASSERTIONS else None
    if at is None or len(items) <= at or items[at].type not in ("interpreted_string_literal", "raw_string_literal"):
        return None
    return receiver, _text(items[at])[1:-1], items[at + 1 :]


def left(
    source: str, path: str, repo_dir: str | None, flag_key: str, accessors: tuple[str, ...], key_texts: frozenset[str]
) -> list[str]:
    """The testify stubs and call assertions of the flag's read in ``source`` (each one's
    text), on a receiver :func:`is_mock` proves a testify mock: the read named in the
    string, and the key spelled anywhere in the arguments after it."""
    from flag_cleanup import go_handle_reads, key_const, mock_stubs

    names = {n for group in go_handle_reads.readers_of(accessors).values() for n in group}
    names |= {rule_synthesis.plain_name(a) for a in accessors}
    if not any(f'"{n}"' in source for n in names):
        return []
    root = syntax._parse(source, "go")
    consts = [k.name for k in key_const.key_consts(root, source.encode("utf-8"), "go", flag_key)]
    key = re.compile(mock_stubs._key(flag_key, [*consts, *key_texts]))
    found: list[str] = []
    for node in cross_file_keys.walk(root):
        described = method_call(node)
        if described is None:
            continue
        receiver, method, after = described
        if method not in names or not any(key.search(_text(a)) for a in after):
            continue
        if is_mock(receiver, path, source, repo_dir):
            found.append(" ".join(_text(node).split())[:120])
    return found
