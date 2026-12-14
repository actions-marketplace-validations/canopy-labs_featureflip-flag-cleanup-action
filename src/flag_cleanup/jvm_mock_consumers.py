"""Whether a Kotlin MockK any-key stub can answer a read of the removed flag.

``every { rb.isFeatureEnabled(any()) } returns true`` answers every key, so
at the treatment it pins (``true`` while the flag is removed as off) it would
keep a test on the branch the run deletes, and
:func:`flag_cleanup.mock_stubs.undecided` refuses it. That is only so when
something the test runs asks that mock for THIS flag. This module proves the
opposite for one shape, and the stub then stays as it is written:

* ``rb`` is a local ``val rb = mockk<T>(...)`` of the function holding the
  stub, and every other use of it in that function is the receiver of a call
  inside an ``every``/``coEvery``/``verify``/``coVerify`` block, or a whole
  argument of a call ``C(...)``;
* each such ``C`` is the one class of that name the checkout declares, in
  Kotlin, with no secondary constructor, no factory function and no
  typealias of the name, and is the ``C`` the test file binds (imported by
  name, or in its package with no import of another ``C``);
* the function never calls ``callOriginal``;
* the parameter that takes ``rb`` is a plain constructor parameter or a
  ``private`` property, and every use of it in the class is the receiver of
  a call of a read callee, which names its key as a string literal, or as
  ``Owner.ENTRY`` of the checkout's one enum class ``Owner``, which holds
  this flag's key as a plain literal in another entry, at a position where
  ``ENTRY`` holds a different plain string; and none of those keys is this
  flag's.

Anything else (the mock handed to a function, stored, captured, delegated, a
spy, a key passed in, a property others can read) is not proven, and the
stub refuses as before. Java and Mockito are not judged here.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

from tree_sitter import Node

from flag_cleanup import source_index, syntax

#: The MockK blocks whose receiver calls only record or check the mock.
_DSL_BLOCKS = frozenset({"every", "coEvery", "verify", "coVerify"})


def _text(node: Node, data: bytes) -> str:
    return data[node.start_byte : node.end_byte].decode("utf-8", "replace")


def _walk(node: Node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children))


def _parse(source: str) -> tuple[Node, bytes] | None:
    data = source.encode("utf-8")
    root = syntax._parse(source, "kt")
    if root.has_error:
        return None
    return root, data


def _ancestor(node: Node, kind: str) -> Node | None:
    current = node.parent
    while current is not None and current.type != kind:
        current = current.parent
    return current


def _identifiers(node: Node, data: bytes, name: str) -> list[Node]:
    return [n for n in _walk(node) if n.type == "identifier" and _text(n, data) == name]


def _is_label(identifier: Node) -> bool:
    """Whether ``identifier`` is the name of a named argument (``name = x``)."""
    parent = identifier.parent
    return (
        parent is not None
        and parent.type == "value_argument"
        and len(parent.named_children) == 2
        and parent.named_children[0] == identifier
    )


def _receiver_call(identifier: Node) -> Node | None:
    """The ``call_expression`` ``identifier.m(...)`` whose receiver is
    ``identifier`` itself, or ``None``."""
    navigation = identifier.parent
    if navigation is None or navigation.type != "navigation_expression":
        return None
    if navigation.named_children[0] != identifier or len(navigation.named_children) != 2:
        return None
    call = navigation.parent
    if call is None or call.type != "call_expression" or call.named_children[0] != navigation:
        return None
    return call


def _callee_member(call: Node, data: bytes) -> str:
    return _text(call.named_children[0].named_children[1], data)


def _value_arguments(call: Node) -> list[Node]:
    arguments = next((c for c in call.named_children if c.type == "value_arguments"), None)
    return [] if arguments is None else [c for c in arguments.named_children if c.type == "value_argument"]


def _in_dsl_block(call: Node, data: bytes) -> bool:
    """Whether ``call`` sits directly in the lambda of ``every { }`` & co."""
    lambda_ = call.parent
    if lambda_ is None or lambda_.type != "lambda_literal":
        return False
    annotated = lambda_.parent
    owner = annotated.parent if annotated is not None and annotated.type == "annotated_lambda" else None
    if owner is None or owner.type != "call_expression":
        return False
    head = owner.named_children[0]
    return head.type == "identifier" and _text(head, data) in _DSL_BLOCKS


def _string_literal(node: Node, data: bytes) -> str | None:
    """The value of a plain string literal (no template), else ``None``."""
    if node.type != "string_literal":
        return None
    if any(c.type not in ('"', "string_content") for c in node.children):
        return None
    return "".join(_text(c, data) for c in node.children if c.type == "string_content")


class _Repo:
    """The checkout's Kotlin and Java sources, read once per question."""

    def __init__(self, repo_dir: str, originals: Mapping[str, str]) -> None:
        self.files: list[tuple[str, str]] = []
        before = {str(Path(p).resolve()): text for p, text in originals.items()}
        for entry in source_index.files(repo_dir, (".kt", ".kts", ".java")):
            path = str(entry.path)
            if str(Path(path).resolve()) in before:
                # As the customer wrote it: a read this run folded was one the
                # test ran through the mock.
                self.files.append((path, before[str(Path(path).resolve())]))
                continue
            try:
                self.files.append((path, Path(path).read_text(encoding="utf-8")))
            except (OSError, UnicodeDecodeError):
                self.files.append((path, ""))

    def only_kotlin_class(self, name: str, enum: bool = False) -> tuple[Node, bytes, str] | None:
        """The one top-level Kotlin class ``name`` of the checkout, its file's
        bytes and package; ``None`` when there is not exactly one, or a Java
        type, a function or a typealias of the name could be meant instead."""
        spelled = re.compile(rf"\b(?:class|interface|object|enum|record|typealias|fun|val|var)\s+(?:<[^>]*>\s*)?{re.escape(name)}\b")
        hits = [(path, text) for path, text in self.files if not text or spelled.search(text)]
        found: list[tuple[Node, bytes, str]] = []
        for path, text in hits:
            if not text or not path.endswith((".kt", ".kts")):
                return None
            parsed = _parse(text)
            if parsed is None:
                return None
            root, data = parsed
            for node in _walk(root):
                if _declares_value(node, data, name):
                    # A local or property of the name (`val C = { ... }`) that can be
                    # invoked shadows the class: `C(rb)` may be that call.
                    return None
                if node.type in ("type_alias", "function_declaration", "object_declaration"):
                    head = next((c for c in node.named_children if c.type == "identifier"), None)
                    if head is not None and _text(head, data) == name:
                        return None
                if node.type == "class_declaration":
                    head = next((c for c in node.named_children if c.type == "identifier"), None)
                    if head is not None and _text(head, data) == name:
                        if node.parent is None or node.parent.type != "source_file":
                            return None
                        found.append((node, data, _package(text)))
        if len(found) != 1:
            return None
        node, data, package = found[0]
        modifiers = next((c for c in node.named_children if c.type == "modifiers"), None)
        is_enum = modifiers is not None and "enum" in _text(modifiers, data).split()
        if is_enum != enum:
            return None
        return found[0]


def _declares_value(node: Node, data: bytes, name: str) -> bool:
    """Whether ``node`` declares a local, property or parameter called ``name``."""
    if node.type == "property_declaration":
        names = [c for v in node.named_children if v.type == "variable_declaration" for c in v.named_children[:1]]
    elif node.type in ("parameter", "class_parameter"):
        names = node.named_children[:1]
    else:
        return False
    return any(c.type == "identifier" and _text(c, data) == name for c in names)


def _package(text: str) -> str:
    match = re.search(r"^\s*package\s+([\w.]+)", text, re.MULTILINE)
    return match.group(1) if match else ""


def _binds(test_text: str, name: str, package: str) -> bool:
    """Whether the test file's ``name`` is the class declared in ``package``:
    imported by that name, or in the same package with no import naming another."""
    imports = re.findall(r"^\s*import\s+([\w.]+)(?:\s+as\s+(\w+))?", test_text, re.MULTILINE)
    named = [(path, alias) for path, alias in imports if (alias or path.rsplit(".", 1)[-1]) == name]
    if named:
        return all(path == f"{package}.{name}" and not alias for path, alias in named)
    if any(alias == name for _, alias in imports):
        return False
    return _package(test_text) == package


def _key_is_other(argument: Node, data: bytes, flag_key: str, repo: _Repo) -> bool:
    """Whether a read's key argument is provably a key other than ``flag_key``.

    ``Owner.ENTRY`` counts only when the enum spells its keys the way the run
    reads this flag's: another entry is constructed with ``flag_key`` as a
    plain literal at some position, and ``ENTRY`` holds a different plain
    string at that position, with no argument of it naming the key."""
    expression = argument.named_children[-1] if argument.named_children else None
    if expression is None or (len(argument.named_children) != 1):
        return False  # a named argument, or nothing
    literal = _string_literal(expression, data)
    if literal is not None:
        return literal != flag_key
    if expression.type != "navigation_expression" or len(expression.named_children) != 2:
        return False
    owner, entry = expression.named_children
    if owner.type != "identifier" or entry.type != "identifier":
        return False
    found = repo.only_kotlin_class(_text(owner, data), enum=True)
    if found is None:
        return False
    node, enum_data, package = found
    if not _binds(data.decode("utf-8", "replace"), _text(owner, data), package):
        return False
    body = next((c for c in node.named_children if c.type == "enum_class_body"), None)
    if body is None:
        return False
    keys: dict[str, list[str | None]] = {}
    for candidate in body.named_children:
        if candidate.type != "enum_entry":
            continue
        head = next((c for c in candidate.named_children if c.type == "identifier"), None)
        if head is None or any(c.type == "class_body" for c in candidate.named_children):
            return False
        arguments = _value_arguments(candidate)
        if any(len(a.named_children) != 1 for a in arguments):
            return False
        keys[_text(head, enum_data)] = [_string_literal(a.named_children[0], enum_data) for a in arguments]
    mine = keys.get(_text(entry, data))
    if mine is None or flag_key in mine or any(
        flag_key in _text(a, enum_data) for a in _value_arguments_of(body, _text(entry, data), enum_data)
    ):
        return False
    positions = {i for spelled in keys.values() for i, value in enumerate(spelled) if value == flag_key}
    return bool(positions) and all(i < len(mine) and mine[i] is not None for i in positions)


def _value_arguments_of(body: Node, name: str, data: bytes) -> list[Node]:
    for candidate in body.named_children:
        head = next((c for c in candidate.named_children if c.type == "identifier"), None)
        if candidate.type == "enum_entry" and head is not None and _text(head, data) == name:
            return _value_arguments(candidate)
    return []


def _class_parameter(node: Node, data: bytes, call: Node, argument: Node, call_data: bytes) -> Node | None:
    """The primary-constructor parameter of class ``node`` (in ``data``) that
    ``argument`` of ``call`` (in ``call_data``) binds, or ``None`` when that is
    not certain."""
    if any(c.type == "secondary_constructor" for c in _walk(node)):
        return None
    primary = next((c for c in node.named_children if c.type == "primary_constructor"), None)
    parameters = next((c for c in primary.named_children if c.type == "class_parameters"), None) if primary else None
    if parameters is None:
        return None
    declared = [c for c in parameters.named_children if c.type == "class_parameter"]
    if any("vararg" in _text(c, data).split() for c in declared):
        return None
    arguments = _value_arguments(call)
    if any(c.type == "annotated_lambda" for c in call.named_children):
        return None
    index = arguments.index(argument)
    if len(argument.named_children) == 2:  # `name = rb`
        wanted = _text(argument.named_children[0], call_data)
        return next(
            (p for p in declared if _text(next(c for c in p.named_children if c.type == "identifier"), data) == wanted),
            None,
        )
    if any(len(a.named_children) != 1 for a in arguments[:index]) or index >= len(declared):
        return None
    return declared[index]


def _plainly_constructed(node: Node, data: bytes, call: Node, name: str, repo: _Repo) -> bool:
    """Whether ``name(...)`` in ``call`` can only be a call of the class's
    primary constructor: it is visible (neither the class nor the constructor
    is ``private``, ``internal`` or ``protected``), the call passes exactly as
    many arguments as the constructor takes, and nothing declares an ``invoke``
    on the class's companion, inherited by it, or as an extension on any receiver
    in any file (:func:`_declares_extension_invoke`), which ``C(...)`` could call instead."""
    hidden = re.compile(r"\b(?:private|internal|protected)\b")
    modifiers = next((c for c in node.named_children if c.type == "modifiers"), None)
    if modifiers is not None and hidden.search(_text(modifiers, data)):
        return False
    primary = next((c for c in node.named_children if c.type == "primary_constructor"), None)
    if primary is None:
        return False
    parameters = next((c for c in primary.named_children if c.type == "class_parameters"), None)
    if parameters is None:
        return False
    head = data[primary.start_byte : parameters.start_byte].decode("utf-8", "replace")
    if hidden.search(head):
        return False
    if len(_value_arguments(call)) != len([c for c in parameters.named_children if c.type == "class_parameter"]):
        return False
    companions = [n for n in _walk(node) if n.type == "companion_object"]
    if not companions:
        return True
    # With a companion, `C(...)` may be a call of its `invoke`, declared in it,
    # inherited from a supertype, or an extension anywhere (also through an
    # import alias). Sound by construction: the companion must have no supertype
    # and no `invoke` member, and no Kotlin file may declare an extension
    # `invoke` on any receiver at all.
    for companion in companions:
        body = next((c for c in companion.named_children if c.type == "class_body"), None)
        head = data[companion.start_byte : (body.start_byte if body is not None else companion.end_byte)]
        if b":" in head:
            return False
        if body is not None and any(
            n.type == "function_declaration" and _function_named(n, data, "invoke") for n in _walk(body)
        ):
            return False
    return not _declares_extension_invoke(repo)


def _declares_extension_invoke(repo: _Repo) -> bool:
    """Whether any Kotlin file declares a function named ``invoke`` with a
    receiver type, however it is spelled across lines or imports. A file that
    mentions ``invoke`` and does not parse counts as declaring one."""
    for path, text in repo.files:
        if not path.endswith((".kt", ".kts")) or "invoke" not in text:
            continue
        parsed = _parse(text)
        if parsed is None:
            return True
        root, data = parsed
        for node in _walk(root):
            if node.type != "function_declaration" or not _function_named(node, data, "invoke"):
                continue
            # The receiver is the type before the `.` ahead of the name.
            if any(c.type == "." for c in node.children):
                return True
    return False


def _function_named(function: Node, data: bytes, name: str) -> bool:
    return any(c.type == "identifier" and _text(c, data).strip("`") == name for c in function.named_children)


def _consumer_proven(
    test_text: str, call: Node, data: bytes, argument: Node, flag_key: str, reads: frozenset[str], repo: _Repo
) -> bool:
    head = call.named_children[0]
    if head.type != "identifier":
        return False
    found = repo.only_kotlin_class(_text(head, data))
    if found is None:
        return False
    node, class_data, package = found
    if not _binds(test_text, _text(head, data), package):
        return False
    if not _plainly_constructed(node, class_data, call, _text(head, data), repo):
        return False
    parameter = _class_parameter(node, class_data, call, argument, data)
    if parameter is None:
        return False
    modifiers = next((c for c in parameter.named_children if c.type == "modifiers"), None)
    words = _text(parameter, class_data).split()
    if ("val" in words or "var" in words) and (modifiers is None or "private" not in _text(modifiers, class_data).split()):
        return False
    name_node = next(c for c in parameter.named_children if c.type == "identifier")
    name = _text(name_node, class_data)
    for use in _identifiers(node, class_data, name):
        if use == name_node or _is_label(use):
            continue
        # Only reads: any other call could be an extension or scope function
        # (`let`, `apply`) that hands the mock on.
        call_node = _receiver_call(use)
        if call_node is None or _callee_member(call_node, class_data) not in reads:
            return False
        arguments = _value_arguments(call_node)
        if not arguments or not _key_is_other(arguments[0], class_data, flag_key, repo):
            return False
    return True


def stub_is_unconsumed(
    statement: Node,
    data: bytes,
    source: str,
    repo_dir: str,
    flag_key: str,
    reads: frozenset[str],
    originals: Mapping[str, str] = {},
) -> bool:
    """Whether the Kotlin MockK any-key stub ``statement`` provably answers no
    read of ``flag_key`` (see the module docstring). Classes are judged as the
    customer wrote them: ``originals`` maps each file the run changed to its
    text before the run."""
    read_calls = [
        n for n in _walk(statement)
        if n.type == "call_expression"
        and n.named_children
        and n.named_children[0].type == "navigation_expression"
        and len(n.named_children[0].named_children) == 2
        and _callee_member(n, data) in reads
    ]
    if len(read_calls) != 1 or not _in_dsl_block(read_calls[0], data):
        return False
    receiver = read_calls[0].named_children[0].named_children[0]
    if receiver.type != "identifier":
        return False
    name = _text(receiver, data)
    function = _ancestor(statement, "function_declaration")
    if function is None:
        return False
    declarations = [
        n for n in _identifiers(function, data, name)
        if n.parent is not None and n.parent.type in ("variable_declaration", "parameter", "lambda_parameters", "class_parameter")
    ]
    if len(declarations) != 1 or declarations[0].parent.parent.type != "property_declaration":
        return False
    declaration = declarations[0].parent.parent
    # The local must be declared before the stub, in a block that holds it:
    # otherwise the name may be a property of the test class.
    scope = declaration.parent
    if (
        declaration.end_byte > statement.start_byte
        or scope is None
        or not (scope.start_byte <= statement.start_byte and statement.end_byte <= scope.end_byte)
    ):
        return False
    if "val" not in [c.type for c in declaration.children]:
        return False
    initialiser = next((c for c in declaration.named_children if c.type == "call_expression"), None)
    if initialiser is None or _text(initialiser.named_children[0], data) != "mockk":
        return False
    if "callOriginal" in _text(function, data):
        return False  # a stub that runs the real member, which may read this flag
    repo = _Repo(repo_dir, originals)
    for use in _identifiers(function, data, name):
        if use == declarations[0] or _is_label(use):
            continue
        call = _receiver_call(use)
        if call is not None and _in_dsl_block(call, data):
            continue
        argument = use.parent
        if argument is None or argument.type != "value_argument" or argument.named_children[-1] != use:
            return False
        arguments = argument.parent
        consumer = arguments.parent if arguments is not None else None
        if consumer is None or consumer.type != "call_expression":
            return False
        if not _consumer_proven(source, consumer, data, argument, flag_key, reads, repo):
            return False
    return True
