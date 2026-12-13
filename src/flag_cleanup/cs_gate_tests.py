"""A C# unit test whose only subject is an attribute gate the removal deletes.

::

    [Theory]
    [InlineData(nameof(CheckoutController.RedirectAsync))]
    public void Owner_endpoints_are_gated(string methodName)
    {
        var method = typeof(CheckoutController).GetMethod(methodName);
        Assert.NotNull(method);
        var attribute = method.GetCustomAttributes<RequireFeatureAttribute>().SingleOrDefault();
        Assert.NotNull(attribute);

        var featureService = Substitute.For<IFeatureService>();
        featureService.IsEnabled(FeatureFlagKeys.Checkout, Arg.Any<bool>()).Returns(true);
        Assert.True(attribute.FeatureCheck(featureService));
        featureService.IsEnabled(FeatureFlagKeys.Checkout, Arg.Any<bool>()).Returns(false);
        Assert.False(attribute.FeatureCheck(featureService));
    }

Served ``true``, a gate attribute named in ``accessors`` is deleted from the
action it gates (``[RequireFeature(FeatureFlagKeys.Checkout)]``). A test that
reflects on that attribute and nothing else then finds none and fails, and
there is nothing left for it to test. So it goes, as a ``test`` row.

A closed rule, every point checked, or the test is left as it was, and
:func:`reflections_left` then refuses the flag:

* the method is a test (``[Fact]``, ``[Theory]``, ``[Test]``, ``[TestCase]``,
  ``[TestMethod]``, ``[DataTestMethod]``), and every statement of its body is
  one of: ``var m = typeof(C).GetMethod(X);``; ``var a = m.GetCustomAttributes<A>()``
  followed by ``.SingleOrDefault()``, ``.Single()``, ``.FirstOrDefault()`` or
  ``.First()``, or ``m.GetCustomAttribute<A>()``, where ``A`` is one of the
  ``accessors`` (with or without its ``Attribute`` suffix); ``Assert.NotNull(m)``
  or ``Assert.NotNull(a)``; ``var f = Substitute.For<T>();``; a stub of
  another accessor on ``f`` whose first argument spells the key and whose other
  arguments are ``Arg.Any<…>()``, answered by ``.Returns(true)`` or
  ``.Returns(false)``; ``Assert.True(a.P(f))`` or ``Assert.False(a.P(f))``.
  At least one statement asserts on ``a``;
* ``X`` is a string literal, ``nameof(C.N)``, or the test's one ``string``
  parameter, read nowhere else, whose every row is ``[InlineData(…)]`` of one
  such literal or ``nameof``: no other data source;
* ``C`` is declared in the checkout, every part of it parses, and every method
  named by ``X`` in it carries exactly one ``A`` attribute, of one argument
  spelling the key: the literal, or a constant whose every declaration in the
  checkout has the key for its value. That is the attribute the run deletes; if
  it cannot, the read it leaves refuses the whole flag.

Served ``false`` the gate attribute refuses the flag, so nothing here runs.

The test's name must also be spelled nowhere else in the checkout (another
test calling it, a ``nameof``, a ``MemberData``, a string): deleting it
would break that, or change what runs.

:func:`reflections_left` is closed: once those tests are gone, any other
reflection on a gate attribute type anywhere in the checkout refuses the
flag, a helper in another file included, unless it reads a member no
gate of this key decorates.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

from tree_sitter import Node

from flag_cleanup import source_index

_TESTS = frozenset({"Fact", "Theory", "Test", "TestCase", "TestMethod", "DataTestMethod"})
_FIRST = frozenset({"SingleOrDefault", "Single", "FirstOrDefault", "First"})


def _text(node: Node | None) -> str:
    return node.text.decode("utf-8", "replace") if node is not None else ""


def _flat(node: Node | None) -> str:
    return re.sub(r"\s+", "", _text(node))


def _simple(spelled: str) -> str:
    spelled = re.sub(r"<.*", "", spelled.strip(), flags=re.S)
    return re.split(r"\s*(?:\.|::)\s*", spelled)[-1]


def _attribute_name(spelled: str) -> str:
    simple = _simple(spelled)
    return simple[: -len("Attribute")] if simple.endswith("Attribute") and simple != "Attribute" else simple


def _attributes(declaration: Node) -> list[Node]:
    return [
        attribute
        for attribute_list in declaration.children
        if attribute_list.type == "attribute_list"
        for attribute in attribute_list.named_children
        if attribute.type == "attribute"
    ]


def resolve(
    source: str,
    flag_key: str,
    treatment: bool,
    accessors: Iterable[str],
    repo_dir: str,
) -> tuple[str, list]:
    """``source`` without every test of the module docstring's shape, and a
    ``test`` row for each. ``source`` itself, and nothing, otherwise."""
    from flag_cleanup import constant_args_csharp, mock_stubs, rule_synthesis, wrapper_csharp

    if not treatment or "GetCustomAttribute" not in source:
        return source, []
    names = frozenset(rule_synthesis.plain_name(a) for a in accessors)
    gates = frozenset(_attribute_name(n) for n in names)
    removed: list = []
    for _ in range(64):
        root = wrapper_csharp.parse(source)
        if root.has_error:
            break
        data = source.encode("utf-8")
        test = next(
            (
                node
                for node in _walk(root)
                if node.type == "method_declaration"
                and _gate_test(node, data, flag_key, names, gates, repo_dir)
                and _named_once(_text(node.child_by_field_name("name")), repo_dir)
            ),
            None,
        )
        if test is None:
            break
        start, end = constant_args_csharp._test_span(test, data)
        removed.append(mock_stubs.Removal(mock_stubs.TEST, _text(test.child_by_field_name("name"))))
        source = (data[:start] + data[end:]).decode("utf-8")
    return source, removed


def _named_once(name: str, repo_dir: str) -> bool:
    """Whether ``name`` is spelled as a word exactly once in the checkout's
    C# and Razor files (its declaration): another test calling it, a
    ``nameof``, a ``MemberData`` or a string would break, or run it, once
    it goes."""
    word = re.compile(rf"(?<![\w@]){re.escape(name)}(?!\w)")
    count = 0
    for file in source_index.files(repo_dir, (".cs", ".razor", ".cshtml"), with_ignored=True):
        try:
            text = Path(file.path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False
        count += len(word.findall(text))
        if count > 1:
            return False
    return count == 1


def _walk(node: Node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children))


def _gate_test(
    method: Node, data: bytes, flag_key: str, names: frozenset[str], gates: frozenset[str], repo_dir: str
) -> bool:
    if not {_attribute_name(_text(a.child_by_field_name("name"))) for a in _attributes(method)} & _TESTS:
        return False
    body = method.child_by_field_name("body")
    if body is None or body.type != "block":
        return False
    parameters = method.child_by_field_name("parameters")
    params = [p for p in (parameters.named_children if parameters is not None else ()) if p.type == "parameter"]
    if len(params) > 1:
        return False
    parameter = _text(params[0].child_by_field_name("name")) if params else None
    if params and _flat(params[0].child_by_field_name("type")) not in ("string", "String", "System.String"):
        return False

    statements = [c for c in body.named_children if c.type != "comment"]
    method_var = attribute_var = double = owner = subject = None
    gate = None
    asserted = False
    for statement in statements:
        flat = _flat(statement)
        found = re.fullmatch(r"var(\w+)=typeof\(([\w.]+)\)\.GetMethod\((.+)\);", flat)
        if found and method_var is None:
            method_var, owner, subject = found.group(1), _simple(found.group(2)), found.group(3)
            continue
        found = re.fullmatch(
            r"var(\w+)=(\w+)\.(?:GetCustomAttributes<([\w.]+)>\(\)\.(\w+)\(\)|GetCustomAttribute<([\w.]+)>\(\));", flat
        )
        if found and attribute_var is None and found.group(2) == method_var:
            spelled = found.group(3) or found.group(5)
            if found.group(4) is not None and found.group(4) not in _FIRST:
                return False
            gate = _attribute_name(spelled)
            if gate not in gates:
                return False
            attribute_var = found.group(1)
            continue
        found = re.fullmatch(r"Assert\.NotNull\((\w+)\);", flat)
        if found and found.group(1) in (method_var, attribute_var) and found.group(1) is not None:
            asserted = asserted or found.group(1) == attribute_var
            continue
        found = re.fullmatch(r"var(\w+)=Substitute\.For<[\w.<>]+>\(\);", flat)
        if found and double is None:
            double = found.group(1)
            continue
        found = re.fullmatch(r"(\w+)\.(\w+)\((.*)\)\.Returns\((true|false)\);", flat)
        if found and found.group(1) == double and found.group(2) in names and found.group(2) != gate:
            arguments = _split(found.group(3))
            if not arguments or not _spells_key(arguments[0], flag_key, repo_dir):
                return False
            if any(not re.fullmatch(r"Arg\.Any<[\w.?]+>\(\)", a) for a in arguments[1:]):
                return False
            continue
        found = re.fullmatch(r"Assert\.(?:True|False)\((\w+)\.\w+\((\w+)\)\);", flat)
        if found and found.group(1) == attribute_var and attribute_var is not None and found.group(2) == double:
            asserted = True
            continue
        return False
    if method_var is None or attribute_var is None or not asserted or owner is None or subject is None:
        return False
    if parameter is not None and len(re.findall(rf"(?<![\w.]){re.escape(parameter)}\b", _text(body))) != 1:
        return False
    targets = _targets(method, subject, parameter, owner)
    if not targets:
        return False
    return _owner_gated(owner, targets, gate, flag_key, repo_dir)


def _split(arguments: str) -> list[str]:
    parts, depth, current = [], 0, ""
    for ch in arguments:
        if ch in "(<[":
            depth += 1
        elif ch in ")>]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += ch
    if current:
        parts.append(current)
    return parts


def _name_of(spelled: str, owner: str) -> str | None:
    """The method name a literal or ``nameof(C.N)`` spells, or None."""
    literal = re.fullmatch(r'"(\w+)"', spelled)
    if literal:
        return literal.group(1)
    named = re.fullmatch(r"nameof\(([\w.]+)\)", spelled)
    if named:
        parts = named.group(1).split(".")
        if len(parts) >= 2 and parts[-2] != owner:
            return None
        return parts[-1]
    return None


def _targets(method: Node, subject: str, parameter: str | None, owner: str) -> set[str] | None:
    if parameter is None or subject != parameter:
        name = _name_of(subject, owner)
        return {name} if name is not None else None
    targets: set[str] = set()
    for attribute in _attributes(method):
        name = _attribute_name(_text(attribute.child_by_field_name("name")))
        if name == "Theory":
            if attribute.child_by_field_name("arguments") is not None:
                return None
            continue
        if name != "InlineData":
            return None
        arguments = attribute.named_children[-1] if attribute.named_children else None
        given = [a for a in arguments.named_children if a.type == "attribute_argument"] if arguments is not None else []
        if len(given) != 1:
            return None
        target = _name_of(_flat(given[0]), owner)
        if target is None:
            return None
        targets.add(target)
    return targets or None


def _spells_key(argument: str, flag_key: str, repo_dir: str) -> bool:
    if argument == f'"{flag_key}"':
        return True
    if not re.fullmatch(r"[\w.]+", argument):
        return False
    return _only_the_key(argument.rsplit(".", 1)[-1], flag_key, repo_dir)


def _only_the_key(name: str, flag_key: str, repo_dir: str) -> bool:
    """Whether the checkout declares a constant ``name``, and every one of that
    name has ``flag_key`` for its value."""
    memo = source_index.run_memo("cs_gate_tests.only_the_key")
    key = (source_index.checkout_root(repo_dir), name, flag_key)
    if memo is not None and key in memo:
        return memo[key]
    declared = re.compile(rf"\bconst\s+(?:string|String|System\.String)\s+{re.escape(name)}\s*=\s*([^;]*);")
    values: list[str] = []
    readable = True
    for file in source_index.files(repo_dir, (".cs",), with_ignored=True):
        try:
            text = Path(file.path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            readable = False
            break
        values += [v.strip() for v in declared.findall(text)]
    result = readable and bool(values) and all(v == f'"{flag_key}"' for v in values)
    if memo is not None:
        memo[key] = result
    return result


def _owner_gated(owner: str, targets: set[str], gate: str, flag_key: str, repo_dir: str) -> bool:
    """Whether every method of ``targets`` declared in the checkout's type
    ``owner`` (each part of it) carries exactly one ``gate`` attribute, of the
    key alone, and each target is declared there at least once."""
    from flag_cleanup import wrapper_csharp

    head = re.compile(rf"\b(?:class|record|struct)\s+{re.escape(owner)}\b")
    seen: set[str] = set()
    parts = 0
    for file in source_index.files(repo_dir, (".cs",), with_ignored=True):
        try:
            text = Path(file.path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False
        if not head.search(text):
            continue
        root = wrapper_csharp.parse(text)
        if root.has_error:
            return False
        for node in _walk(root):
            if node.type not in ("class_declaration", "record_declaration", "struct_declaration"):
                continue
            if _text(node.child_by_field_name("name")) != owner:
                continue
            parts += 1
            body = node.child_by_field_name("body")
            for member in body.named_children if body is not None else ():
                if member.type != "method_declaration":
                    continue
                name = _text(member.child_by_field_name("name"))
                if name not in targets:
                    continue
                gated = [
                    a for a in _attributes(member) if _attribute_name(_text(a.child_by_field_name("name"))) == gate
                ]
                if len(gated) != 1:
                    return False
                arguments = gated[0].named_children[-1] if len(gated[0].named_children) > 1 else None
                given = (
                    [a for a in arguments.named_children if a.type == "attribute_argument"]
                    if arguments is not None
                    else []
                )
                if len(given) != 1 or not _spells_key(_flat(given[0]), flag_key, repo_dir):
                    return False
                seen.add(name)
    return parts > 0 and seen == targets


def reflections_left(
    repo_dir: str, gate_paths: Iterable[str], accessors: Iterable[str], flag_key: str
) -> list[str]:
    """``path:line`` of each place in the checkout's C# that may read a gate
    attribute this run deletes, once the tests :func:`resolve` deleted are
    gone. Any of them may assert the gate is there, and fail once it goes.

    Closed. ``G`` is the gate attribute types the removal deletes
    (:func:`_deleted_gates`) and every base type of them the checkout
    declares (:func:`_gate_family`). A spelling of ``G`` is a simple name of
    one, with or without its ``Attribute`` suffix, or a ``using X =`` alias
    of one (:func:`_spellings`). Listed:

    * every identifier spelling ``G`` outside an attribute, a type
      declaration, a base list, a ``using`` directive and a call of a method
      of that name (:func:`_mention_allowed`), unless it is the type of a
      reflection :func:`_reads_no_gate_of_the_key` proves cannot see a gate of
      this key: a ``nameof``, an ``is``/``as``, a cast, a helper's type
      argument all refuse;
    * every string literal equal to a spelling of ``G``;
    * every read of attributes not typed by a type of ``G``
      (``GetCustomAttributes()``/``(bool)``, ``CustomAttributes``,
      ``GetCustomAttributesData()``, ``Attribute.GetCustomAttributes(m…)``, or
      a read typed ``Attribute``/``object`` or by a ``Type`` value), unless its
      subject is proven as above or its only consumer is a filter to a type
      that is neither in ``G`` nor may be a base of one, or an exact-type
      comparison with types outside ``G`` (:func:`_enumeration_allowed`).

    A subject is proven when it is ``typeof(C)`` or ``typeof(C).GetMethod(n)``
    as :func:`_subject_proven` says, or when it resolves to a finite set of
    types (:func:`flag_cleanup.cs_type_sets.subject_types`: test data rows,
    callers of a helper, a namespace of ``Assembly.GetTypes()``) none of
    which carries a gate of this key in any part, member or checkout base
    (:func:`_types_proven`). Residual risk: a type a source generator adds
    to a swept namespace.

    A file that cannot be read or parsed is listed whole."""
    from flag_cleanup import rule_synthesis, wrapper_csharp

    gate_paths = list(gate_paths)
    if not gate_paths:
        return []
    named = {_attribute_name(rule_synthesis.plain_name(a)) for a in accessors} - {""}
    deleted = _deleted_gates(gate_paths, named, flag_key, repo_dir)
    if not deleted:
        return []
    family, known = _gate_family(deleted, repo_dir)
    spellings = _spellings(family, repo_dir)
    gates = sorted(family)
    word = re.compile(rf"(?<![\w]){'|'.join(re.escape(s) for s in sorted(spellings, key=len, reverse=True))}(?!\w)")
    enumerates = re.compile(r"\b(?:GetCustomAttributes?|GetCustomAttributesData|CustomAttributes|IsDefined)\b")
    left: list[str] = []
    for file in source_index.files(repo_dir, (".cs",), with_ignored=True):
        try:
            text = Path(file.path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            left.append(str(file.path))
            continue
        if not word.search(text) and not enumerates.search(text):
            continue
        root = wrapper_csharp.parse(text)
        if root.has_error:
            left.append(str(file.path))
            continue
        lines: set[int] = set()
        for node in _walk(root):
            if node.type == "identifier" and _text(node).lstrip("@") in spellings:
                if not _mention_allowed(node, gates, flag_key, repo_dir):
                    lines.add(node.start_point[0] + 1)
            elif node.type in ("string_literal", "verbatim_string_literal", "raw_string_literal"):
                if _literal_content(_text(node)) in spellings:
                    lines.add(node.start_point[0] + 1)
            elif _enumeration(node) is not None:
                if not _enumeration_allowed(node, spellings, family, known, gates, flag_key, repo_dir):
                    lines.add(node.start_point[0] + 1)
        left += [f"{file.path}:{line}" for line in sorted(lines)]
    return left


_REFLECTS = frozenset({"GetCustomAttributes", "GetCustomAttribute", "IsDefined"})
_ENUMERATES = frozenset({"GetCustomAttributes", "GetCustomAttribute", "GetCustomAttributesData", "IsDefined"})
_UNTYPED = frozenset({"Attribute", "System.Attribute", "global::System.Attribute", "object", "Object", "System.Object",
                      "global::System.Object"})
_STATIC_ATTRIBUTE = frozenset({"Attribute", "System.Attribute", "global::System.Attribute"})
_ENUM = frozenset({"Enum", "System.Enum", "global::System.Enum"})
_FILTERS = frozenset({"Where", "Any", "Count", "LongCount", "First", "FirstOrDefault", "Single", "SingleOrDefault",
                      "Last", "LastOrDefault"})
_DECLARES = frozenset({"class_declaration", "record_declaration", "struct_declaration", "interface_declaration",
                       "constructor_declaration", "destructor_declaration", "method_declaration"})


def _deleted_gates(gate_paths: list[str], named: set[str], flag_key: str, repo_dir: str) -> set[str]:
    """The names in ``named`` that some gate file gives an attribute whose
    argument may spell the key (:func:`_may_spell_key`): every attribute type
    the removal can delete. A gate file that cannot be read or parsed keeps
    all of ``named``."""
    from flag_cleanup import wrapper_csharp

    found: set[str] = set()
    for path in gate_paths:
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return set(named)
        root = wrapper_csharp.parse(text)
        if root.has_error:
            return set(named)
        for node in _walk(root):
            if node.type != "attribute":
                continue
            name = _attribute_name(_text(node.child_by_field_name("name")))
            if name not in named or name in found:
                continue
            arguments = node.named_children[-1] if len(node.named_children) > 1 else None
            given = [a for a in arguments.named_children if a.type == "attribute_argument"] if arguments else []
            if not given or any(_may_spell_key(_flat(a), flag_key, repo_dir) for a in given):
                found.add(name)
    return found


def _gate_family(deleted: set[str], repo_dir: str) -> tuple[set[str], bool]:
    """``deleted`` and every base type of them the checkout declares (names
    without the ``Attribute`` suffix), and whether every base of them is
    known: each is declared in the checkout, or is ``System.Attribute``. A
    gate type declared outside the checkout has bases nothing here can read."""
    from flag_cleanup import wrapper_csharp

    family = set(deleted)
    known = True
    queue = list(deleted)
    while queue:
        name = queue.pop()
        head = re.compile(rf"\b(?:class|record|struct|interface)\s+@?{re.escape(name)}(?:Attribute)?\b")
        declared = False
        for file in source_index.files(repo_dir, (".cs",), with_ignored=True):
            try:
                text = Path(file.path).read_text(encoding="utf-8", errors="replace")
            except OSError:
                return family, False
            if not head.search(text):
                continue
            root = wrapper_csharp.parse(text)
            if root.has_error:
                return family, False
            for node in _walk(root):
                if node.type not in ("class_declaration", "record_declaration", "struct_declaration",
                                     "interface_declaration"):
                    continue
                if _attribute_name(_text(node.child_by_field_name("name"))) != name:
                    continue
                declared = True
                bases = next((c for c in node.named_children if c.type == "base_list"), None)
                for base in _base_names(_text(bases)) if bases is not None else ():
                    if base == "Attribute":
                        continue
                    simple = _attribute_name(base)
                    if not _declared_in_checkout(base, repo_dir):
                        known = False
                    elif simple not in family:
                        family.add(simple)
                        queue.append(simple)
        if not declared:
            known = False
    return family, known


def _spellings(family: set[str], repo_dir: str) -> set[str]:
    """Each name of ``family`` with and without its ``Attribute`` suffix, and
    every ``using X =`` alias (file-level or global) of one."""
    memo = source_index.run_memo("cs_gate_tests.spellings")
    key = (source_index.checkout_root(repo_dir), frozenset(family))
    if memo is not None and key in memo:
        return set(memo[key])
    spellings = {s for name in family for s in (name, f"{name}Attribute")}
    alias = re.compile(r"\busing\s+(@?\w+)\s*=\s*(?:global::)?([\w.]+)")
    for file in source_index.files(repo_dir, (".cs",), with_ignored=True):
        try:
            text = Path(file.path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for match in alias.finditer(text):
            if _attribute_name(match.group(2)) in family:
                spellings.add(match.group(1).lstrip("@"))
    if memo is not None:
        memo[key] = frozenset(spellings)
    return spellings


def _literal_content(literal: str) -> str | None:
    found = re.fullmatch(r'@?"([^"\\]*)"|"""\s*(.*?)\s*"""', literal, flags=re.S)
    if found is None:
        return None
    return found.group(1) if found.group(1) is not None else found.group(2)


_TYPE_WRAPPERS = frozenset(
    {"identifier", "qualified_name", "alias_qualified_name", "generic_name", "nullable_type", "array_type"}
)


def _in_type_position(node: Node | None) -> bool:
    """Whether ``node``, a name a reflection pattern matched, sits in a type
    position: a generic type argument or a ``typeof`` (through qualification,
    ``?`` and ``[]``). Anything else is an expression, which names no type."""
    while node is not None and node.type in _TYPE_WRAPPERS:
        if node.parent is None or node.parent.type not in _TYPE_WRAPPERS:
            break
        node = node.parent
    parent = node.parent if node is not None else None
    return parent is not None and parent.type in ("type_argument_list", "typeof_expression")


def _mention_allowed(node: Node, gates: list[str], flag_key: str, repo_dir: str) -> bool:
    """Whether the identifier ``node``, spelling a type of ``G``, cannot read
    a gate: it names an attribute, declares a type, constructor or method, is
    in a base list or a ``using`` directive, or is the name of a method
    called. Otherwise only a reflection
    :func:`_reads_no_gate_of_the_key` proves is allowed."""
    top = node
    while top.parent is not None and top.parent.type in ("qualified_name", "alias_qualified_name", "generic_name"):
        top = top.parent
    parent = top.parent
    if parent is None:
        return False
    if parent.type == "attribute" and parent.child_by_field_name("name") == top:
        return True
    if parent.type in _DECLARES and parent.child_by_field_name("name") == top:
        return True
    if parent.type == "member_access_expression" and parent.child_by_field_name("name") == top:
        call = parent.parent
        if call is not None and call.type == "invocation_expression" and call.child_by_field_name("function") == parent:
            return True
    if parent.type == "invocation_expression" and parent.child_by_field_name("function") == top:
        return True
    ancestor = parent
    while ancestor is not None and ancestor.type not in _DECLARES and ancestor.type != "compilation_unit":
        if ancestor.type in ("base_list", "using_directive"):
            return True
        ancestor = ancestor.parent
    if not _in_type_position(node):
        return False
    return _reads_no_gate_of_the_key(node, b"", gates, flag_key, repo_dir)


def _enumeration(node: Node) -> tuple[Node | None, str | None] | None:
    """For a read of attributes, ``(subject, type)``: the member read, and the
    attribute type spelled (``None`` untyped, ``"?"`` a ``Type`` value).
    ``None`` for anything else."""
    if node.type == "member_access_expression":
        if _text(node.child_by_field_name("name")) != "CustomAttributes":
            return None
        call = node.parent
        if call is not None and call.type == "invocation_expression" and call.child_by_field_name("function") == node:
            return None
        return node.child_by_field_name("expression"), None
    if node.type != "invocation_expression":
        return None
    function = node.child_by_field_name("function")
    if function is None or function.type != "member_access_expression":
        return None
    name = function.child_by_field_name("name")
    if name is None:
        return None
    spelled = _text(name.child_by_field_name("name") or name.named_children[0]) if name.type == "generic_name" else _text(name)
    if spelled not in _ENUMERATES:
        return None
    if spelled == "IsDefined" and _flat(function.child_by_field_name("expression")) in _ENUM:
        return None  # `Enum.IsDefined(value)`: no member's attributes
    arguments = node.child_by_field_name("arguments")
    given = [a.named_children[-1] for a in (arguments.named_children if arguments is not None else ())
             if a.type == "argument" and a.named_children]
    receiver = function.child_by_field_name("expression")
    if _flat(receiver) in _STATIC_ATTRIBUTE:
        subject = given[0] if given else None
        given = given[1:]
    else:
        subject = receiver
    if name.type == "generic_name":
        types = next((c for c in name.named_children if c.type == "type_argument_list"), None)
        return subject, _flat(types)[1:-1] if types is not None else "?"
    if not given or given[0].type == "boolean_literal":
        return subject, None
    if given[0].type == "typeof_expression":
        written = given[0].named_children[0] if given[0].named_children else None
        return subject, _flat(written) if written is not None else "?"
    return subject, "?"


def _enumeration_allowed(
    node: Node, spellings: set[str], family: set[str], known: bool, gates: list[str], flag_key: str, repo_dir: str
) -> bool:
    """Whether a read of attributes cannot see a gate of ``G``: typed by a
    spelling of ``G`` (left to :func:`_mention_allowed`) or by another
    resolved type, its subject proven (:func:`_subject_proven`), or its only
    consumer a filter to a type that is neither in ``G`` nor may be a base of
    one."""
    subject, written = _enumeration(node)
    if written not in (None, "?"):
        simple = _simple(written)
        if simple in spellings or _attribute_name(simple) in family:
            return True
        if written not in _UNTYPED:
            return True
    if subject is not None and _subject_proven(subject, gates, flag_key, repo_dir):
        return True
    return _filtered_away(node, spellings, family, known, repo_dir)


def _filtered_away(node: Node, spellings: set[str], family: set[str], known: bool, repo_dir: str) -> bool:
    """Whether the read ``node`` is consumed only by ``.OfType<T>()`` or a
    ``Where``/``Any``/``Count``/``First``… whose one lambda is ``a is T``,
    ``a is T x`` or ``a.GetType() == typeof(T)``, with ``T`` resolved and
    neither in ``G`` nor a possible base of one: removing a gate's attribute
    then cannot change the result."""
    access = node.parent
    if access is None or access.type != "member_access_expression" or access.child_by_field_name("expression") != node:
        return False
    call = access.parent
    if call is None or call.type != "invocation_expression" or call.child_by_field_name("function") != access:
        return False
    name = access.child_by_field_name("name")
    arguments = call.child_by_field_name("arguments")
    given = [a for a in (arguments.named_children if arguments is not None else ()) if a.type == "argument"]
    if name is not None and name.type == "generic_name":
        if _text(name.child_by_field_name("name") or name.named_children[0]) != "OfType" or given:
            return False
        types = next((c for c in name.named_children if c.type == "type_argument_list"), None)
        if types is None or len(types.named_children) != 1:
            return False
        return _not_a_gate_base(_flat(types.named_children[0]), spellings, family, known, repo_dir)
    if name is None or _text(name) not in _FILTERS or len(given) != 1:
        return False
    lambda_ = given[0].named_children[-1] if given[0].named_children else None
    if lambda_ is None or lambda_.type != "lambda_expression":
        return False
    parameters = [c for c in lambda_.named_children if c.type in ("implicit_parameter", "parameter", "parameter_list")]
    body = lambda_.child_by_field_name("body")
    if len(parameters) != 1 or body is None:
        return False
    parameter = _flat(parameters[0]).strip("()")
    if not re.fullmatch(r"\w+", parameter):
        return False
    flat = _flat(body)
    tested = None
    if body.type == "is_pattern_expression" and _flat(body.child_by_field_name("expression")) == parameter:
        pattern = body.child_by_field_name("pattern")
        if pattern is not None and pattern.type in ("constant_pattern", "type_pattern"):
            tested = _flat(pattern)
        elif pattern is not None and pattern.type == "declaration_pattern":
            tested = _flat(pattern.child_by_field_name("type"))
    elif body.type == "binary_expression":
        found = re.fullmatch(
            rf"{parameter}\.GetType\(\)==typeof\(([\w.]+)\)|typeof\(([\w.]+)\)=={parameter}\.GetType\(\)", flat
        )
        if found is not None:
            # Exact type equality: no base of a gate type is ever equal to it.
            exact = found.group(1) or found.group(2)
            return _simple(exact) not in spellings and _attribute_name(_simple(exact)) not in family
    elif body.type == "invocation_expression":
        found = re.fullmatch(rf"@?(\w+)\.Contains\({parameter}\.GetType\(\)\)", flat)
        if found is not None:
            listed = _type_set(body, found.group(1))
            return listed is not None and all(
                _simple(t) not in spellings and _attribute_name(_simple(t)) not in family for t in listed
            )
    if tested is None or not re.fullmatch(r"(?:global::)?[\w.]+", tested):
        return False
    return _not_a_gate_base(tested, spellings, family, known, repo_dir)


def _type_set(node: Node, name: str) -> frozenset[str] | None:
    """The simple names of the ``typeof`` entries of a field ``name`` of
    ``node``'s class nothing adds to or replaces an entry of
    (:func:`flag_cleanup.cs_type_sets._type_set`)."""
    from flag_cleanup import cs_type_sets

    return cs_type_sets._type_set(node, name)


def _not_a_gate_base(written: str, spellings: set[str], family: set[str], known: bool, repo_dir: str) -> bool:
    """Whether ``written`` is a type that is neither in ``G`` nor may be a
    base of a type of ``G``: one the checkout declares outside ``G``, or, when
    every base of ``G`` is known, any type but ``Attribute``/``object``."""
    simple = _simple(written)
    if simple in spellings or _attribute_name(simple) in family or written in _UNTYPED or simple in _UNTYPED:
        return False
    if re.search(rf"\b(?:class|record|struct|interface|enum)\s+@?{re.escape(simple)}\b", _checkout_type_heads(repo_dir)):
        return True
    return known


def _checkout_type_heads(repo_dir: str) -> str:
    """Every type declaration head of the checkout's C#, one per line."""
    memo = source_index.run_memo("cs_gate_tests.type_heads")
    key = source_index.checkout_root(repo_dir)
    if memo is not None and key in memo:
        return memo[key]
    head = re.compile(r"\b(?:class|record|struct|interface|enum)\s+@?\w+")
    found: list[str] = []
    for file in source_index.files(repo_dir, (".cs",), with_ignored=True):
        try:
            found += head.findall(Path(file.path).read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    result = "\n".join(found)
    if memo is not None:
        memo[key] = result
    return result


def _reads_no_gate_of_the_key(node: Node, data: bytes, gates: list[str], flag_key: str, repo_dir: str) -> bool:
    """Whether ``node``, a gate attribute type named in a reflection, reads
    the attributes of a member no gate of this key decorates, so deleting
    this key's gates cannot change what it reads, whatever is then done with it.

    Closed: the reflection is ``X.GetCustomAttribute(s)<A>()``, or
    ``X.GetCustomAttribute(s)(typeof(A)…)``/``X.IsDefined(typeof(A)…)``, and
    ``X`` is proven by :func:`_subject_proven`."""
    while node is not None and node.type in ("identifier", "qualified_name", "alias_qualified_name"):
        if node.parent is None or node.parent.type not in ("qualified_name", "alias_qualified_name"):
            break
        node = node.parent
    parent = node.parent if node is not None else None
    if parent is None:
        return False
    if parent.type == "type_argument_list":
        generic = parent.parent
        if generic is None or generic.type != "generic_name" or len(parent.named_children) != 1:
            return False
        name = _text(generic.child_by_field_name("name") or generic.named_children[0])
        access = generic.parent
        if access is None or access.type != "member_access_expression" or access.child_by_field_name("name") != generic:
            return False
        if name not in ("GetCustomAttributes", "GetCustomAttribute"):
            return False
    elif parent.type == "typeof_expression":
        argument = parent.parent
        arguments = argument.parent if argument is not None and argument.type == "argument" else None
        call = arguments.parent if arguments is not None and arguments.type == "argument_list" else None
        if call is None or call.type != "invocation_expression" or arguments.named_children[0] != argument:
            return False
        access = call.child_by_field_name("function")
        if access is None or access.type != "member_access_expression":
            return False
        if _text(access.child_by_field_name("name")) not in _REFLECTS:
            return False
    else:
        return False
    subject = access.child_by_field_name("expression")
    if subject is None or _flat(subject) in _STATIC_ATTRIBUTE:
        return False
    return _subject_proven(subject, gates, flag_key, repo_dir)


def _subject_proven(subject: Node, gates: list[str], flag_key: str, repo_dir: str) -> bool:
    """Whether the member ``subject`` whose attributes are read carries no
    gate of this key, inherited or its own. ``subject`` is ``typeof(C)`` (the
    class), ``typeof(C).GetMethod(arg)`` with one argument, or a local
    assigned once, in the same method, by ``var m = typeof(C).GetMethod(arg);``
    and never reassigned. ``arg`` is a literal, a ``nameof``, or the method's
    one parameter, never reassigned and fed only by ``[InlineData]`` rows of
    those (:func:`_targets`). Every type the checkout calls ``C`` must then
    give neither itself nor a method of that name a gate whose argument may
    spell the key (:func:`_no_gate`)."""
    flat = _flat(subject)
    method = subject
    while method is not None and method.type != "method_declaration":
        method = method.parent
    if method is None:
        return False
    whole_type = re.fullmatch(r"typeof\(([\w.]+)\)", flat)
    if whole_type is None and re.fullmatch(r"typeof\(([\w.]+)\)\.GetMethod\(([^,()]+|nameof\([\w.]+\))\)", flat) is None \
            and not re.fullmatch(r"\w+", flat):
        return _types_proven(subject, gates, flag_key, repo_dir)
    if whole_type is not None:
        return _no_gate(_simple(whole_type.group(1)), None, gates, flag_key, repo_dir)
    looked_up = re.fullmatch(r"typeof\(([\w.]+)\)\.GetMethod\(([^,()]+|nameof\([\w.]+\))\)", flat)
    if looked_up is None and re.fullmatch(r"\w+", flat):
        body = _text(method)
        declared = re.findall(
            rf"\bvar\s+{re.escape(flat)}\s*=\s*(typeof\s*\([\w.\s]+\)\s*\.\s*GetMethod\s*\((?:[^,()]+|nameof\s*\([\w.\s]+\))\))\s*;",
            body,
        )
        if len(declared) != 1 or len(re.findall(rf"(?<![\w.]){re.escape(flat)}\s*(?:=(?!=)|\+\+|--|[-+*/%&|^]=|\?\?=)", body)) != 1:
            return _types_proven(subject, gates, flag_key, repo_dir)
        if re.search(rf"\b(?:ref|out)\s+{re.escape(flat)}\b", body) or _reassigned(method, flat):
            return False
        looked_up = re.fullmatch(r"typeof\(([\w.]+)\)\.GetMethod\(([^,()]+|nameof\([\w.]+\))\)", re.sub(r"\s+", "", declared[0]))
    if looked_up is None:
        return _types_proven(subject, gates, flag_key, repo_dir)
    owner = _simple(looked_up.group(1))
    parameters = method.child_by_field_name("parameters")
    params = [p for p in (parameters.named_children if parameters is not None else ()) if p.type == "parameter"]
    parameter = _text(params[0].child_by_field_name("name")) if len(params) == 1 else None
    if parameter is not None and looked_up.group(2) == parameter and _reassigned(method, parameter):
        return False
    targets = _targets(method, looked_up.group(2), parameter, owner)
    return bool(targets) and _no_gate(owner, targets, gates, flag_key, repo_dir)


def _types_proven(subject: Node, gates: list[str], flag_key: str, repo_dir: str) -> bool:
    """Whether ``subject`` resolves to a finite set of types
    (:func:`flag_cleanup.cs_type_sets.subject_types`) none of which, in any
    part, member or nested type, nor any base of it the checkout declares,
    carries a gate attribute whose argument may spell the key."""
    from flag_cleanup import cs_type_sets

    types = cs_type_sets.subject_types(subject, repo_dir)
    return types is not None and all(_type_ungated(name, gates, flag_key, repo_dir, set()) for name in types)


def _type_ungated(name: str, gates: list[str], flag_key: str, repo_dir: str, seen: set[str]) -> bool:
    """Whether no declaration the checkout gives the type ``name`` (every
    part, with everything inside it) nor any checkout base of it carries a
    gate of ``gates`` (or a ``using`` alias of one) whose argument may spell
    the key. A type the checkout does not declare carries none of its gates."""
    from flag_cleanup import wrapper_csharp

    if name in seen:
        return True
    top = not seen
    seen.add(name)
    memo = source_index.run_memo("cs_gate_tests.type_ungated")
    key = (source_index.checkout_root(repo_dir), name, tuple(gates), flag_key)
    if memo is not None and key in memo:
        return memo[key]
    from flag_cleanup import cs_type_sets

    spelled = {_attribute_name(s) for s in _spellings(set(gates), repo_dir)}
    index = cs_type_sets.declaring_files(repo_dir)
    result = "*" not in index
    bases: set[str] = set()
    for path in index.get(name, []) if result else ():
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            result = False
            break
        root = wrapper_csharp.parse(text)
        if root.has_error:
            result = False
            break
        for node in _walk(root):
            if node.type not in ("class_declaration", "record_declaration", "struct_declaration",
                                 "interface_declaration") or _text(node.child_by_field_name("name")) != name:
                continue
            listed = next((c for c in node.named_children if c.type == "base_list"), None)
            bases |= set(_base_names(_text(listed))) if listed is not None else set()
            for attribute in _walk(node):
                if attribute.type != "attribute":
                    continue
                if _attribute_name(_text(attribute.child_by_field_name("name"))) not in spelled:
                    continue
                arguments = attribute.named_children[-1] if len(attribute.named_children) > 1 else None
                given = [a for a in arguments.named_children if a.type == "attribute_argument"] if arguments else []
                if not given or any(_may_spell_key(_flat(a), flag_key, repo_dir) for a in given):
                    result = False
                    break
            if not result:
                break
        if not result:
            break
    if result:
        result = all(_type_ungated(base, gates, flag_key, repo_dir, seen) for base in sorted(bases))
    if memo is not None and top:
        memo[key] = result
    return result


def _reassigned(method: Node, name: str) -> bool:
    """Whether ``name`` may be written anywhere in ``method`` (its lambdas
    and local functions included) after it is declared, so that only a
    mention that is a plain read leaves it holding its first value: assigned
    (alone or in a tuple), compound-assigned, incremented, passed by
    reference (``ref``, ``out`` or ``in``), aliased by a ``ref`` expression
    (a ``ref`` local's initializer, a ``ref`` return), or its address or a
    reference to it taken (``&``, ``__makeref``)."""
    for node in _walk(method):
        if node.type != "identifier" or _text(node) != name:
            continue
        parent = node.parent
        if parent is not None and parent.type == "argument":
            if {_text(c) for c in parent.children if not c.is_named} & {"ref", "out", "in"}:
                return True
        if parent is not None and (
            parent.type in ("ref_expression", "makeref_expression")
            or parent.type == "prefix_unary_expression" and _text(parent).lstrip().startswith("&")
        ):
            return True
        target = node
        while target.parent is not None and target.parent.type in ("parenthesized_expression", "tuple_expression") or (
            target.parent is not None
            and target.parent.type == "argument"
            and target.parent.parent is not None
            and target.parent.parent.type == "tuple_expression"
        ):
            target = target.parent
        parent = target.parent
        if parent is None:
            continue
        if parent.type == "assignment_expression" and parent.child_by_field_name("left") == target:
            return True
        if parent.type in ("prefix_unary_expression", "postfix_unary_expression") and re.search(
            r"\+\+|--", _text(parent)
        ):
            return True
    return False


def _no_gate(owner: str, targets: set[str] | None, gates: list[str], flag_key: str, repo_dir: str) -> bool:
    """Whether every part of the checkout's type ``owner`` parses and neither
    it (``targets`` None) nor any method named in ``targets`` carries a gate
    attribute whose argument may spell the key, own or inherited.

    A one-argument ``GetMethod(name)`` returns the type's own public method
    of that name over any base's, so a target whose every declaration in
    ``owner`` is ``public``, neither ``override`` nor ``new``, reads only its
    own attributes. Otherwise (read whole, a non-public or overriding
    declaration) ``owner`` must derive from nothing the checkout declares."""
    from flag_cleanup import wrapper_csharp

    head = re.compile(rf"\b(?:class|record|struct)\s+{re.escape(owner)}\b")
    parts = 0
    seen: set[str] = set()
    own = True
    based = False
    for file in source_index.files(repo_dir, (".cs",), with_ignored=True):
        try:
            text = Path(file.path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False
        if not head.search(text):
            continue
        root = wrapper_csharp.parse(text)
        if root.has_error:
            return False
        for node in _walk(root):
            if node.type not in ("class_declaration", "record_declaration", "struct_declaration"):
                continue
            if _text(node.child_by_field_name("name")) != owner:
                continue
            parts += 1
            bases = next((c for c in node.named_children if c.type == "base_list"), None)
            if bases is not None and any(_declared_in_checkout(b, repo_dir) for b in _base_names(_text(bases))):
                based = True
            body = node.child_by_field_name("body")
            members = [node] if targets is None else [
                m for m in (body.named_children if body is not None else ())
                if m.type == "method_declaration" and _text(m.child_by_field_name("name")) in targets
            ]
            for member in members:
                if targets is not None:
                    modifiers = {_text(c) for c in member.children if c.type == "modifier"}
                    if "public" not in modifiers or {"override", "new"} & modifiers:
                        own = False
                    seen.add(_text(member.child_by_field_name("name")))
                for attribute in _attributes(member):
                    if _attribute_name(_text(attribute.child_by_field_name("name"))) not in gates:
                        continue
                    arguments = attribute.named_children[-1] if len(attribute.named_children) > 1 else None
                    given = [a for a in arguments.named_children if a.type == "attribute_argument"] if arguments else []
                    if not given or any(_may_spell_key(_flat(a), flag_key, repo_dir) for a in given):
                        return False
    if parts == 0 or (targets is not None and seen != targets):
        return False
    return not based or (targets is not None and own)


def _base_names(base_list: str) -> list[str]:
    """The simple names a ``base_list``'s text derives from."""
    names = []
    for part in re.sub(r"<[^<>]*>", "", base_list.lstrip(":")).split(","):
        part = re.sub(r"\(.*", "", part).strip()
        if part:
            names.append(part.rsplit(".", 1)[-1])
    return names


def _declared_in_checkout(name: str, repo_dir: str) -> bool:
    """Whether a ``.cs`` file of the checkout declares a class or record ``name``
    (or cannot be read)."""
    head = re.compile(rf"\b(?:class|record)\s+@?{re.escape(name)}\b")
    for file in source_index.files(repo_dir, (".cs",), with_ignored=True):
        try:
            if head.search(Path(file.path).read_text(encoding="utf-8", errors="replace")):
                return True
        except OSError:
            return True
    return False


def _may_spell_key(argument: str, flag_key: str, repo_dir: str) -> bool:
    """Whether an attribute argument may hold the key: anything but a string
    literal of another value, or a name every checkout declaration of which
    is a ``const`` string literal of another value."""
    argument = re.sub(r"^\w+\s*[:=]", "", argument)
    if re.fullmatch(r'@?"[^"\\]*"', argument):
        return argument.lstrip("@") == f'"{flag_key}"'
    if not re.fullmatch(r"[\w.]+", argument):
        return True
    name = re.escape(argument.rsplit(".", 1)[-1])
    declared = re.compile(rf"(?<![\w.]){name}\s*=\s*([^;,]*)[;,]")
    const = re.compile(rf"\bconst\s+(?:string|String|System\.String)\s+{name}\s*=\s*@?\"([^\"\\]*)\"\s*;")
    values: list[str] = []
    others = 0
    for file in source_index.files(repo_dir, (".cs",), with_ignored=True):
        try:
            text = Path(file.path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return True
        found = const.findall(text)
        values += found
        others += len(declared.findall(text)) - len(found)
    return not values or others > 0 or flag_key in values
