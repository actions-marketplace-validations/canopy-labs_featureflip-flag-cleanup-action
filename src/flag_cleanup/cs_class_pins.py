"""C# stubs of the REMOVED value that run before a test rather than in it.

Two places set a double's answer for tests without being a test::

    public JobTests()                                   // xunit; NUnit [SetUp], MSTest [TestInitialize]
    {
        _features.IsEnabled(Keys.Cleanup).Returns(true);
    }

    private static void Arrange(SutProvider<Job> sutProvider)
    {
        sutProvider.GetDependency<IFeatureService>().IsEnabled(Keys.Cleanup).Returns(true);
    }

A per-test setup runs before every test of its class, and a helper runs in
every test that calls it. When the value they stub is the one the removal
deletes, each such test ran the removed branch: it goes, as a test stubbing
that value itself does, unless it stubs the kept value itself afterwards
(that stub goes and the test stays). The setup's or helper's stub goes too.

The setup is the C# form of the PHP before-hook rule. What has to hold, each
checked, or nothing here is decided and the stub is left to refuse the flag:

* Setup: a parameterless instance constructor (no initializer) or an instance
  ``[SetUp]``/``[TestInitialize]`` method, whose every statement describing
  the read is a recognised literal stub of the removed value, written
  directly in its body, on an instance field or property of the class built
  as a double in the class (``new …``, ``Substitute.For``, ``Mock.Of``,
  ``A.Fake``). The class is not ``partial``, ``abstract``, ``static`` or
  nested, generic or primary-constructed, lists no base but
  ``IDisposable``/``IAsyncDisposable``/``IAsyncLifetime`` (a fixture or a
  base class's tests would share the answer), has no ``[Collection]``, and
  its name is spelled nowhere else (this file outside it, any other ``.cs``
  file): a derived class runs the setup before tests of its own. It holds no
  ``#if`` region, and no instance method but the setup carries an attribute
  without being a recognised test (``[RetryFact]`` runs as one). Nothing else in the class outside its tests describes the read or
  spells the key.
* Helper: a ``private`` method of the class (not a test, the setup, partial,
  abstract, virtual or attributed), the only method of its name in the file,
  holding exactly one statement describing the read: a literal stub of the
  removed value, written directly in its body, on one of its parameters or
  an instance field. Every mention of its name is a bare call inside a
  statement written directly in a test's body of the same class, reached
  only through arguments, receivers, ``await``, a local's initializer or an
  assignment (never a lambda, a condition or a short-circuit), and no string
  names it.
* Each governed test (every test of the class; every test calling the helper)
  holds no other mention of the read or the key than its own recognised
  stubs and verifications. Stubs it holds are literals, written directly in
  its body, one value; under a helper, stubs of the kept value follow every
  call of it. A test holding none, or only verifications, goes.

A setup and a helper pinning the key in one class decide nothing.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from tree_sitter import Node

#: Interfaces a test class may list that share nothing between tests.
_PLAIN_BASES = frozenset({"IDisposable", "IAsyncDisposable", "IAsyncLifetime"})
#: Per-test setup methods (NUnit, MSTest). One-time setups share their answer.
_SETUP_MARKERS = frozenset({"SetUp", "TestInitialize"})
#: What a governed helper call may sit under on its way up to the test's
#: statement: each is evaluated whenever that statement runs.
_EVALUATED = frozenset(
    {
        "argument", "argument_list", "invocation_expression", "member_access_expression",
        "await_expression", "parenthesized_expression", "cast_expression", "equals_value_clause",
        "variable_declarator", "variable_declaration", "assignment_expression",
        "expression_statement", "local_declaration_statement",
    }
)
#: Initialisers that build a fresh double owned by the test class.
_BUILT = re.compile(
    r"^\s*(?:new\b|Substitute\s*\.\s*(?:For|ForPartsOf)\s*<|Mock\s*\.\s*Of\s*<|A\s*\.\s*Fake\s*<)"
)
_STRINGS = frozenset(
    {"string_literal", "verbatim_string_literal", "raw_string_literal", "interpolated_string_expression"}
)


@dataclass(frozen=True)
class Statement:
    node: Node
    #: ``stub``/``verification``/None, as :func:`flag_cleanup.mock_stubs._recognise` reads it.
    kind: str | None
    #: ``True``/``False`` for a literal stub, else None.
    value: bool | None


def _text(node: Node, data: bytes) -> str:
    return data[node.start_byte : node.end_byte].decode("utf-8", "replace")


def _walk(node: Node) -> Iterable[Node]:
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children))


def _modifiers(node: Node, data: bytes) -> set[str]:
    return {_text(c, data) for c in node.children if c.type == "modifier"}


def _attributes(node: Node, data: bytes) -> set[str]:
    from flag_cleanup import mock_stubs

    return {
        mock_stubs._simple_name(_text(attribute, data))
        for attribute_list in node.children
        if attribute_list.type == "attribute_list"
        for attribute in attribute_list.named_children
        if attribute.type == "attribute"
    }


def _member_of(node: Node) -> Node | None:
    """The method, constructor or other member ``node`` is written in."""
    ancestor = node.parent
    while ancestor is not None:
        if ancestor.type in (
            "method_declaration", "constructor_declaration", "field_declaration", "property_declaration",
            "destructor_declaration", "operator_declaration", "indexer_declaration", "event_declaration",
        ):
            return ancestor
        ancestor = ancestor.parent
    return None


def _class_of(member: Node) -> Node | None:
    holder = member.parent
    owner = holder.parent if holder is not None and holder.type == "declaration_list" else None
    return owner if owner is not None and owner.type == "class_declaration" else None


def _direct(statement: Node, member: Node) -> bool:
    body = member.child_by_field_name("body")
    return body is not None and body.type == "block" and statement.parent is not None and statement.parent.id == body.id


def _is_setup(member: Node, data: bytes) -> bool:
    words = _modifiers(member, data)
    if member.type == "constructor_declaration":
        parameters = member.child_by_field_name("parameters")
        return (
            "static" not in words
            and parameters is not None
            and not parameters.named_children
            and not any(c.type == "constructor_initializer" for c in member.children)
        )
    return (
        member.type == "method_declaration"
        and bool(_attributes(member, data) & _SETUP_MARKERS)
        and not words & {"static", "abstract", "virtual", "override", "partial"}
    )


def _receiver(statement: str) -> str | None:
    """The name a stub's chain starts from: ``_features`` in
    ``_features.Setup(…)``, ``sutProvider`` in ``sutProvider.GetDependency<T>().X(…)``,
    ``fake`` in ``A.CallTo(() => fake.X(…))``."""
    flat = " ".join(statement.split())
    fake = re.match(r"A\s*\.\s*CallTo\s*\(\s*\(\s*\)\s*=>\s*(?:this\s*\.\s*)?([A-Za-z_]\w*)\s*\.", flat)
    if fake is not None:
        return fake.group(1)
    match = re.match(r"(?:this\s*\.\s*)?([A-Za-z_]\w*)\s*\.", flat)
    return match.group(1) if match is not None and match.group(1) != "A" else None


def _instance_double(owner: Node, name: str, data: bytes) -> bool:
    """Whether ``name`` is an instance field or property of ``owner`` that the
    class itself builds as a double, in its initializer or an assignment."""
    body = owner.child_by_field_name("body")
    if body is None:
        return False
    declared = False
    built: list[str] = []
    for member in body.named_children:
        if member.type == "field_declaration":
            if _modifiers(member, data) & {"static", "const"}:
                if any(
                    d.type == "variable_declarator" and _declared_name(d, data) == name for d in _walk(member)
                ):
                    return False
                continue
            for declarator in _walk(member):
                if declarator.type == "variable_declarator" and _declared_name(declarator, data) == name:
                    declared = True
                    value = _initializer(declarator)
                    if value is not None:
                        built.append(_text(value, data))
        elif member.type == "property_declaration":
            label = member.child_by_field_name("name")
            if label is not None and _text(label, data) == name:
                if "static" in _modifiers(member, data):
                    return False
                declared = True
                value = member.child_by_field_name("value")
                if value is not None:
                    built.append(_text(value, data))
    if not declared:
        return False
    spelled = re.escape(name)
    for match in re.finditer(rf"(?<![\w.])(?:this\s*\.\s*)?{spelled}\s*=(?![=>])\s*([^;]*);", _text(body, data)):
        built.append(match.group(1))
    return bool(built) and all(_BUILT.match(b) for b in built)


def _declared_name(declarator: Node, data: bytes) -> str | None:
    name = declarator.child_by_field_name("name") or next(
        (c for c in declarator.children if c.type == "identifier"), None
    )
    return _text(name, data) if name is not None else None


def _initializer(declarator: Node) -> Node | None:
    for child in declarator.named_children:
        if child.type == "equals_value_clause":
            return child.named_children[-1] if child.named_children else None
    seen_name = False
    for child in declarator.named_children:
        if child.type == "identifier" and not seen_name:
            seen_name = True
            continue
        if seen_name:
            return child
    return None


def _top_level(owner: Node) -> bool:
    holder = owner.parent
    return holder is not None and holder.type in (
        "compilation_unit", "namespace_declaration", "file_scoped_namespace_declaration",
    ) or (
        holder is not None
        and holder.type == "declaration_list"
        and holder.parent is not None
        and holder.parent.type == "namespace_declaration"
    )


def _class_shares(owner: Node, data: bytes, checkout: tuple[str, str] | None) -> bool:
    """Whether the answer a setup gives may reach tests other than the class's own."""
    from flag_cleanup import cs_stub_receivers

    words = _modifiers(owner, data)
    if words & {"partial", "abstract", "static"} or not _top_level(owner):
        return True
    if "Collection" in _attributes(owner, data):
        return True
    bases = next((c for c in owner.children if c.type == "base_list"), None)
    if bases is not None and any(
        re.split(r"[<.]", _text(b, data).strip())[0].split(".")[-1] not in _PLAIN_BASES
        and cs_stub_receivers._simple(_text(b, data)) not in _PLAIN_BASES
        for b in bases.named_children
    ):
        return True
    if any(c.type in ("type_parameter_list", "parameter_list") for c in owner.children):
        return True  # generic, or a primary constructor a fixture may be handed to
    name = owner.child_by_field_name("name")
    if name is None or checkout is None:
        return True
    return _named_elsewhere(owner, _text(name, data), data, checkout)


def _named_elsewhere(owner: Node, name: str, data: bytes, checkout: tuple[str, str]) -> bool:
    """Whether ``name`` is a whole word anywhere outside the class: in this
    file around it, or in any other ``.cs`` file of the checkout. A derived
    class runs the setup before its own tests, and no head of a derived
    class (a comment before the colon, ``: Base()``, a ``using`` alias of
    the base) can name it without spelling it somewhere."""
    from flag_cleanup import source_index

    repo_dir, path = checkout
    word = re.compile(rf"(?<![\w@]){re.escape(name)}(?!\w)")
    around = data[: owner.start_byte] + data[owner.end_byte :]
    if word.search(around.decode("utf-8", "replace")):
        return True
    here = Path(path).resolve()
    for file in source_index.files(repo_dir, (".cs",), with_ignored=True):
        if Path(file.path).resolve() == here:
            continue
        try:
            text = Path(file.path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return True
        if name in text and word.search(text):
            return True
    return False


def _blank(text: str, base: int, spans: Iterable[tuple[int, int]]) -> str:
    """``text`` (starting at byte ``base``) with ``spans`` blanked out."""
    encoded = bytearray(text.encode("utf-8"))
    for start, end in spans:
        lo, hi = max(start - base, 0), min(end - base, len(encoded))
        if lo < hi:
            encoded[lo:hi] = b" " * (hi - lo)
    return encoded.decode("utf-8", "replace")


def _spells(text: str, mention: re.Pattern[str], key: re.Pattern[str]) -> bool:
    from flag_cleanup import mock_stubs

    code = mock_stubs._code_only(text)
    return bool(mention.search(code) or key.search(code))


def _evaluated_call(call: Node, test: Node) -> Node | None:
    """The statement of ``test``'s own body that runs ``call`` whenever it
    runs, or None."""
    node = call
    while node.parent is not None:
        parent = node.parent
        body = test.child_by_field_name("body")
        if body is not None and parent.id == body.id:
            return node if node.type in ("expression_statement", "local_declaration_statement") else None
        if parent.type not in _EVALUATED:
            return None
        if parent.type == "assignment_expression" and parent.child_by_field_name("left") == node:
            return None
        node = parent
    return None


def _test_verdict(
    test: Node,
    inside: list[Statement],
    data: bytes,
    mention: re.Pattern[str],
    key: re.Pattern[str],
    kept: bool,
    pin: str,
    after: int | None = None,
) -> str | None:
    """``"doomed"`` (it goes here), ``"left"`` (the stub pass decides it
    the usual way, correctly) or None (nothing can be decided). ``pin`` is
    the double the setup or helper stubs (:func:`_chain`): a test's own stub
    of the kept value overrides it only on that same double."""
    if "static" in _modifiers(test, data):
        return None  # runs with no instance: no constructor before it
    rest = _blank(_text(test, data), test.start_byte, [(s.node.start_byte, s.node.end_byte) for s in inside])
    if _spells(rest, mention, key):
        return None
    stubs = [s for s in inside if s.kind == "stub"]
    if any(s.kind not in ("stub", "verification") for s in inside):
        return None
    if not stubs:
        return "doomed"
    values = {s.value for s in stubs}
    if None in values or len(values) != 1 or not all(_direct(s.node, test) for s in stubs):
        return None
    if values == {kept} and after is not None and any(s.node.start_byte < after for s in stubs):
        return None  # the helper's answer comes later and wins
    if values == {kept} and any(_chain(_text(s.node, data), mention) != pin for s in stubs):
        return None  # another double's answer, which leaves the pinned one
    return "left"


def _chain(statement: str, mention: re.Pattern[str]) -> str | None:
    """The double a stub answers for, whitespace dropped: what precedes
    ``.Setup(`` (Moq), the captured fake (FakeItEasy), or the chain the read
    is called on (NSubstitute)."""
    flat = "".join(statement.split())
    moq = re.match(r"(.+?)\.Setup\(", flat)
    if moq is not None:
        return moq.group(1)
    fake = re.match(r"A\.CallTo\(\(\)=>(.+?)\.\w+\(", flat)
    if fake is not None:
        return fake.group(1)
    found = mention.search(" ".join(statement.split()))
    if found is None:
        return None
    return "".join(" ".join(statement.split())[: found.start()].split()).removesuffix(".") or None


def _answers_every_key(statement: str) -> bool:
    """``ReturnsForAnyArgs``, ``It.IsAny``/``Arg.Any`` beside the key: the
    stub answers other keys too, which deleting it would change."""
    return re.search(r"ForAnyArgs|It\s*\.\s*IsAny|Arg\s*\.\s*Any|A\s*<[^>]*>\s*\._|WithAnyArguments", statement) is not None


def decide(
    root: Node,
    data: bytes,
    statements: list[Statement],
    treatment: bool,
    mention: re.Pattern[str],
    key: re.Pattern[str],
    checkout: tuple[str, str] | None,
    is_test: Callable[[Node], bool],
    test_name: Callable[[Node], str],
) -> tuple[set[int], list[tuple[Node, str]], list[Node]]:
    """``(statement ids decided here, tests to delete with their names, stub
    lines to delete)``."""
    removed = not treatment
    by_class: dict[int, tuple[Node, list[tuple[Statement, Node | None]]]] = {}
    for statement in statements:
        member = _member_of(statement.node)
        owner = _class_of(member) if member is not None else None
        if owner is None:
            continue
        by_class.setdefault(owner.id, (owner, []))[1].append((statement, member))

    decided: set[int] = set()
    doomed: list[tuple[Node, str]] = []
    lines: list[Node] = []
    for owner, held in by_class.values():
        outside = [(s, m) for s, m in held if m is None or not is_test(m)]
        if not outside:
            continue
        setups = [(s, m) for s, m in outside if m is not None and _is_setup(m, data)]
        helpers = [(s, m) for s, m in outside if m is not None and not _is_setup(m, data)]
        if any(m is None for _s, m in outside):
            continue
        if setups and helpers:
            continue
        tests = [m for m in owner.child_by_field_name("body").named_children if is_test(m)] if owner.child_by_field_name("body") else []
        inside: dict[int, list[Statement]] = {}
        for s, m in held:
            if m is not None and is_test(m):
                inside.setdefault(m.id, []).append(s)
        if setups:
            result = _decide_setup(owner, setups, tests, inside, data, removed, mention, key, checkout, is_test)
        else:
            result = _decide_helpers(root, owner, helpers, tests, inside, data, removed, mention, key)
        if result is None:
            continue
        gone, stub_lines = result
        for test in gone:
            doomed.append((test, test_name(test)))
            decided.update(s.node.id for s in inside.get(test.id, ()))
        lines += stub_lines
        decided.update(s.node.id for s in stub_lines_statements(held, stub_lines))
    return decided, doomed, lines


def stub_lines_statements(held: list[tuple[Statement, Node | None]], lines: list[Node]) -> list[Statement]:
    ids = {line.id for line in lines}
    return [s for s, _m in held if s.node.id in ids]


def _methods(owner: Node) -> list[Node]:
    """Every method of the class, those under a preprocessor region included;
    not those of a nested type."""
    found: list[Node] = []
    body = owner.child_by_field_name("body")
    stack = list(body.named_children) if body is not None else []
    while stack:
        node = stack.pop(0)
        if node.type == "method_declaration":
            found.append(node)
        elif node.type.startswith("preproc_"):
            stack = list(node.named_children) + stack
    return found


def _decide_setup(owner, setups, tests, inside, data, removed, mention, key, checkout, is_test):
    members = {m.id for _s, m in setups}
    if len(members) != 1:
        return None
    member = setups[0][1]
    if any(n.type.startswith(("preproc_if", "preproc_elif", "preproc_else")) for n in _walk(owner)):
        return None  # a test or a stub in a region one build sees and another does not
    for method in _methods(owner):
        if method.id == member.id or "static" in _modifiers(method, data) or is_test(method):
            continue
        if _attributes(method, data):
            return None  # a test framework's own attribute (`[RetryFact]`) may run it as a test
    if any(
        s.kind != "stub" or s.value != removed or not _direct(s.node, member) for s, _m in setups
    ):
        return None
    for s, _m in setups:
        receiver = _receiver(_text(s.node, data))
        if receiver is None or not _instance_double(owner, receiver, data):
            return None
    if _class_shares(owner, data, checkout):
        return None
    # Nothing outside the tests but these stubs describes the read or spells the key.
    spans = [(t.start_byte, t.end_byte) for t in tests] + [(s.node.start_byte, s.node.end_byte) for s, _m in setups]
    if _spells(_blank(_text(owner, data), owner.start_byte, spans), mention, key):
        return None
    receivers = {_receiver(_text(s.node, data)) for s, _m in setups}
    chains = {_chain(_text(s.node, data), mention) for s, _m in setups}
    if len(chains) != 1 or None in chains or any(_answers_every_key(_text(s.node, data)) for s, _m in setups):
        return None
    pin = next(iter(chains))
    gone: list[Node] = []
    for test in tests:
        if any(_assigns(test, r, data) for r in receivers):
            return None  # a double of its own, which the setup does not answer for
        verdict = _test_verdict(test, inside.get(test.id, []), data, mention, key, not removed, pin)
        if verdict is None:
            return None
        if verdict == "doomed":
            gone.append(test)
    return gone, [s.node for s, _m in setups]


def _decide_helpers(root, owner, helpers, tests, inside, data, removed, mention, key):
    by_helper: dict[int, tuple[Node, list[Statement]]] = {}
    for s, m in helpers:
        by_helper.setdefault(m.id, (m, []))[1].append(s)
    gone: dict[int, Node] = {}
    lines: list[Node] = []
    for helper, held in by_helper.values():
        if len(held) != 1:
            return None
        stub = held[0]
        if stub.kind != "stub" or stub.value is None or not _direct(stub.node, helper):
            return None
        if stub.value != removed:
            continue  # the kept value: the stub pass deletes the line, as before
        pin = _chain(_text(stub.node, data), mention)
        if pin is None or _answers_every_key(_text(stub.node, data)):
            return None
        calls = _helper_calls(root, owner, helper, tests, data)
        if calls is None:
            return None
        receiver = _receiver(_text(stub.node, data))
        if receiver is None or not (_parameter_of(helper, receiver, data) or _instance_double(owner, receiver, data)):
            return None
        for test, (last, made) in calls.items():
            node = next(t for t in tests if t.id == test)
            handed = {_handed(pin, receiver, helper, call, data) for call in made}
            if None in handed or len(handed) != 1:
                return None
            verdict = _test_verdict(
                node, inside.get(test, []), data, mention, key, not removed, next(iter(handed)), after=last
            )
            if verdict is None:
                return None
            if verdict == "doomed":
                gone[test] = node
        lines.append(stub.node)
    if not lines:
        return None
    return list(gone.values()), lines


def _handed(pin: str, receiver: str, helper: Node, call: Node, data: bytes) -> str | None:
    """The double a call of ``helper`` stubs, as its test spells it: ``pin``
    with the helper's parameter replaced by the plain name the call passes
    for it. None when that argument is anything but a plain name."""
    if pin.startswith("this.") or not _parameter_of(helper, receiver, data):
        return pin  # an instance field, the same in the test
    if not re.match(rf"{re.escape(receiver)}(?!\w)", pin):
        return None
    parameters = [p for p in helper.child_by_field_name("parameters").named_children if p.type == "parameter"]
    index = next(
        i for i, p in enumerate(parameters)
        if (n := p.child_by_field_name("name")) is not None and _text(n, data) == receiver
    )
    arguments = call.child_by_field_name("arguments")
    items = [a for a in arguments.named_children if a.type == "argument"] if arguments is not None else []
    labelled = [a for a in items if a.child_by_field_name("name") is not None]
    if labelled:
        found = [a for a in labelled if _text(a.child_by_field_name("name"), data) == receiver]
        if index < len(items) and items[index].child_by_field_name("name") is None:
            found.append(items[index])
        argument = found[0] if len(found) == 1 else None
    else:
        argument = items[index] if index < len(items) else None
    if argument is None or any(not c.is_named and _text(c, data) in ("ref", "out", "in") for c in argument.children):
        return None
    value = argument.named_children[-1] if argument.named_children else None
    if value is None or value.type != "identifier":
        return None
    return _text(value, data) + pin[len(receiver):]


def _assigns(test: Node, name: str | None, data: bytes) -> bool:
    return name is None or re.search(
        rf"(?<![\w.])(?:this\s*\.\s*)?{re.escape(name)}\s*=(?![=>])", _text(test, data)
    ) is not None


def _parameter_of(method: Node, name: str, data: bytes) -> bool:
    parameters = method.child_by_field_name("parameters")
    return parameters is not None and any(
        p.type == "parameter"
        and (n := p.child_by_field_name("name")) is not None
        and _text(n, data) == name
        for p in parameters.named_children
    )


def _helper_calls(
    root: Node, owner: Node, helper: Node, tests: list[Node], data: bytes
) -> dict[int, tuple[int, list[Node]]] | None:
    """test id -> (where its last call of ``helper`` ends, those calls), when
    every mention of the helper is such a call; None otherwise."""
    words = _modifiers(helper, data)
    if words & {"public", "internal", "protected", "abstract", "virtual", "override", "partial", "extern"}:
        return None
    if "partial" in _modifiers(owner, data) or _attributes(helper, data):
        return None
    label = helper.child_by_field_name("name")
    body = helper.child_by_field_name("body")
    if label is None or body is None or body.type != "block":
        return None
    name = _text(label, data)
    same = [
        n for n in _walk(root)
        if n.type in ("method_declaration", "local_function_statement")
        and (l := n.child_by_field_name("name")) is not None and _text(l, data) == name
    ]
    if len(same) != 1:
        return None
    word = re.compile(rf"(?<![\w$@]){re.escape(name)}(?![\w$])")
    if any(n.type in _STRINGS and word.search(_text(n, data)) for n in _walk(root)):
        return None
    found: dict[int, tuple[int, list[Node]]] = {}
    for node in _walk(root):
        if node.type != "identifier" or _text(node, data) != name or node.id == label.id:
            continue
        call = node.parent
        if call is None or call.type != "invocation_expression" or call.child_by_field_name("function") != node:
            return None
        test = next((t for t in tests if t.start_byte <= call.start_byte < t.end_byte), None)
        if test is None:
            return None
        statement = _evaluated_call(call, test)
        if statement is None:
            return None
        last, made = found.get(test.id, (0, []))
        found[test.id] = (max(last, statement.end_byte), [*made, call])
    return found or None
