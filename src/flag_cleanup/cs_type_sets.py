"""The checkout types a C# reflection subject may stand for.

:func:`subject_types` takes an expression whose attributes are read
(``member.GetCustomAttributes()``) and answers a finite set of type names
such that the expression is one of those types, or a member of one, or
``None`` when it cannot tell. It is an over-approximation: a name in the set
may never be reached, but no type outside it is. A type the checkout does not
declare stands for itself; whoever uses the set walks the checkout's
declarations of each name and their checkout bases.

Closed. A subject resolves through:

* ``typeof(C)`` (not a type parameter, nor a ``using`` alias): ``{C}``;
* a member lookup or the type's relatives on a resolved receiver
  (``GetMethods``/``GetMethod``/``GetMembers``/``GetProperties``/…,
  ``BaseType``, ``DeclaringType``): the receiver's set;
* a subset or an element of a resolved sequence (``Where``, ``ToList``,
  ``ToArray``, ``First``, ``OrderBy``, …), a lambda parameter of a call of
  one of those on it, or a ``foreach`` variable over it;
* an array, collection expression or collection initializer of resolved
  elements: their union;
* ``X.GetTypes()``/``X.GetExportedTypes()`` (every type of the program)
  narrowed by a ``Where`` whose lambda has, among its top-level ``&&``
  conjuncts, ``t.Namespace == "N"`` (every checkout type, nested ones
  included, declared in namespace ``N``) or ``t.Namespace.StartsWith("N")``
  (in any namespace whose name starts so), less ``.Except(F)`` over a
  ``private readonly`` field of ``typeof`` entries that is mentioned nowhere
  else but as a ``Contains`` receiver or an ``Except`` argument (an entry is
  only taken out when the checkout declares a single type of that name);
* a local declared once with an initializer and never written again (every
  mention a plain read, :func:`cs_gate_tests._reassigned`); unless it is a
  single type or member, its contents fixed too (:func:`_contents_fixed`:
  every mention a ``foreach`` source or the receiver of a closed read-only
  list of calls; a flat initializer);
* a parameter never written in its method, its contents fixed the same way
  unless it is typed a single ``Type`` or member, of:

  - a test fed only by ``[InlineData]``/``[TestCase]``/``[DataRow]`` rows,
    ``[MemberData]``/``[TestCaseSource]`` members of its class (a method,
    property or field whose every returned value is a resolved sequence
    mapped into rows ``t => new object[] { t }``, an array of row arrays, a
    ``TheoryData`` initializer, or, for a one-parameter test, a resolved
    sequence) or ``[ClassData(typeof(D))]`` over a ``TheoryData`` subclass
    whose constructors only ``Add`` resolved values; any other attribute on
    the test refuses, as it may supply rows;
  - any other method declared once in the checkout, neither virtual,
    abstract, an override nor an extension, whose name every C# file of the
    checkout mentions only as the method called (comments aside; a
    ``nameof``, a method group, a string of the name, or a mention in Razor
    refuse), with every call passing that parameter positionally: the union
    over the calls' arguments.

Anything else refuses. Residual risk: a type a source generator adds to a
namespace (``GetTypes()`` sees it, the checkout's sources do not).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from tree_sitter import Node

from flag_cleanup import source_index

_LOOKUPS = frozenset({
    "GetMethods", "GetMethod", "GetMembers", "GetMember", "GetProperties", "GetProperty", "GetFields", "GetField",
    "GetEvents", "GetEvent", "GetConstructors", "GetConstructor", "GetRuntimeMethods", "GetRuntimeMethod",
    "GetRuntimeProperties", "GetRuntimeProperty", "GetRuntimeFields", "GetRuntimeEvents", "GetTypeInfo",
    "GetDeclaredMethods", "GetDeclaredMethod", "GetDeclaredProperty",
})
_RELATIVES = frozenset({"BaseType", "DeclaringType", "ReflectedType", "DeclaredMethods", "DeclaredMembers",
                        "DeclaredProperties", "DeclaredFields", "DeclaredConstructors"})
_SUBSETS = frozenset({
    "Where", "ToList", "ToArray", "ToHashSet", "AsEnumerable", "OrderBy", "OrderByDescending", "ThenBy",
    "ThenByDescending", "Distinct", "DistinctBy", "Skip", "Take", "SkipWhile", "TakeWhile", "Reverse", "First",
    "FirstOrDefault", "Single", "SingleOrDefault", "Last", "LastOrDefault", "ElementAt", "ElementAtOrDefault",
    "OfType", "Cast",
})
#: Calls whose lambda's parameter is an element of the receiver.
_ELEMENT_LAMBDAS = _SUBSETS | frozenset({"Any", "All", "Count", "LongCount", "Select", "ForEach", "Sum", "Min",
                                          "Max", "GroupBy", "ToDictionary", "ToLookup"})
_UNIVERSE_CALLS = frozenset({"GetTypes", "GetExportedTypes"})
_TEST_MARKERS = frozenset({"Theory", "Fact", "Test", "TestMethod", "DataTestMethod", "Trait", "Category",
                           "Description", "Explicit", "Ignore", "Skip"})
_ROW_ATTRIBUTES = frozenset({"InlineData", "TestCase", "DataRow"})
_DEPTH = 10


@dataclass(frozen=True)
class _Types:
    """A set of type names, or (``names`` None) every type of the program,
    less ``minus``."""

    names: frozenset[str] | None
    minus: frozenset[str] = field(default_factory=frozenset)

    def union(self, other: _Types) -> _Types:
        if self.names is None or other.names is None:
            return _Types(None)
        return _Types(
            (self.names - self.minus) | (other.names - other.minus)
        )


def _text(node: Node | None) -> str:
    return node.text.decode("utf-8", errors="replace") if node is not None else ""


def _flat(node: Node | None) -> str:
    return re.sub(r"\s+", "", _text(node))


def _walk(node: Node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children))


def _base_name(name: Node | None) -> str:
    if name is None:
        return ""
    if name.type == "generic_name":
        return _text(name.child_by_field_name("name") or name.named_children[0])
    return _text(name)


def subject_types(subject: Node, repo_dir: str) -> frozenset[str] | None:
    """The type names ``subject`` may be, or be a member of (module
    docstring), or ``None``."""
    found = _types(subject, repo_dir, ())
    if found is None or found.names is None:
        return None
    return frozenset(found.names - found.minus)


def _types(node: Node | None, repo_dir: str, path: tuple) -> _Types | None:
    if node is None or len(path) > _DEPTH:
        return None
    kind = node.type
    if kind in ("parenthesized_expression", "argument", "expression_element", "collection_element"):
        if kind == "argument" and (node.child_by_field_name("name") is not None or re.match(
            r"(?:ref|out|in)\b", _text(node)
        )):
            return None
        inner = node.named_children
        return _types(inner[-1] if inner else None, repo_dir, path)
    if kind in ("postfix_unary_expression",) and _text(node).endswith("!"):
        return _types(node.named_children[0] if node.named_children else None, repo_dir, path)
    if kind == "cast_expression":
        return _types(node.child_by_field_name("value"), repo_dir, path)
    if kind == "typeof_expression":
        return _typeof(node, repo_dir)
    if kind in ("array_creation_expression", "implicit_array_creation_expression", "collection_expression",
                "object_creation_expression", "implicit_object_creation_expression", "initializer_expression"):
        return _elements(node, repo_dir, path)
    if kind == "member_access_expression":
        if _text(node.child_by_field_name("name")) in _RELATIVES:
            return _types(node.child_by_field_name("expression"), repo_dir, path)
        return None
    if kind == "conditional_access_expression":
        return None
    if kind == "invocation_expression":
        return _call(node, repo_dir, path)
    if kind == "identifier":
        return _identifier(node, repo_dir, path)
    return None


def _typeof(node: Node, repo_dir: str) -> _Types | None:
    written = node.child_by_field_name("type") or (node.named_children[0] if node.named_children else None)
    if written is None:
        return None
    if written.type == "qualified_name":
        written = written.child_by_field_name("name")
    if written is None or written.type not in ("identifier", "generic_name"):
        return _Types(frozenset()) if written is not None and written.type == "predefined_type" else None
    name = _base_name(written)
    if _type_parameter(node, name) or _aliased(node, name):
        return None
    return _Types(frozenset({name}))


def _type_parameter(node: Node, name: str) -> bool:
    current = node.parent
    while current is not None:
        for child in current.named_children:
            if child.type == "type_parameter_list" and any(
                _text(p.child_by_field_name("name") or (p.named_children[-1] if p.named_children else None)) == name
                for p in child.named_children
            ):
                return True
        current = current.parent
    return False


def _aliased(node: Node, name: str) -> bool:
    root = node
    while root.parent is not None:
        root = root.parent
    return re.search(rf"\busing\s+@?{re.escape(name)}\s*=", _text(root)) is not None


def _elements(node: Node, repo_dir: str, path: tuple) -> _Types | None:
    """The union of a collection's elements; an object creation counts only
    for its initializer (a collection), with no constructor arguments."""
    if node.type in ("object_creation_expression", "implicit_object_creation_expression"):
        arguments = node.child_by_field_name("arguments") or next(
            (c for c in node.named_children if c.type == "argument_list"), None
        )
        if arguments is not None and arguments.named_children:
            return None
    initializer = node if node.type in ("initializer_expression", "collection_expression") else next(
        (c for c in node.named_children if c.type in ("initializer_expression", "collection_expression")), None
    )
    if initializer is None:
        return None
    result = _Types(frozenset())
    for element in initializer.named_children:
        if element.type == "collection_element" and any(c.type == "spread_element" for c in element.named_children):
            return None
        found = _types(element, repo_dir, path)
        if found is None:
            return None
        result = result.union(found)
    return result


def _call(node: Node, repo_dir: str, path: tuple) -> _Types | None:
    function = node.child_by_field_name("function")
    if function is None or function.type != "member_access_expression":
        return None
    name = _base_name(function.child_by_field_name("name"))
    receiver = function.child_by_field_name("expression")
    arguments = [a for a in (node.child_by_field_name("arguments") or node).named_children if a.type == "argument"]
    if name in _UNIVERSE_CALLS:
        if arguments or _declares_method(repo_dir, name):
            return None
        return _Types(None)
    if name in _LOOKUPS:
        found = _types(receiver, repo_dir, path)
        return found if found is not None and found.names is not None else None
    if name in _SUBSETS:
        found = _types(receiver, repo_dir, path)
        if found is None:
            return None
        if name == "Where" and found.names is None and len(arguments) == 1:
            prefix = _namespace_filter(arguments[0])
            if prefix is None:
                return None
            return _Types(_in_namespace(repo_dir, *prefix), found.minus)
        return found
    if name == "Except" and len(arguments) == 1:
        found = _types(receiver, repo_dir, path)
        if found is None:
            return None
        listed = _type_set(node, _flat(arguments[0]))
        if listed is None:
            return found
        single = {t for t in listed if _declared_once(repo_dir, t)}
        return _Types(found.names, found.minus | frozenset(single))
    return None


def _namespace_filter(argument: Node) -> tuple[str, bool] | None:
    """``(N, exact)`` for a lambda ``t => … && t.Namespace == "N" && …``
    (``exact``) or ``… t.Namespace.StartsWith("N") …``."""
    lambda_ = argument.named_children[-1] if argument.named_children else None
    if lambda_ is None or lambda_.type != "lambda_expression":
        return None
    parameters = lambda_.child_by_field_name("parameters")
    parameter = _flat(parameters).strip("()") if parameters is not None else ""
    body = lambda_.child_by_field_name("body")
    if not re.fullmatch(r"\w+", parameter) or body is None:
        return None
    conjuncts = [body]
    found = None
    while conjuncts:
        current = conjuncts.pop()
        while current.type == "parenthesized_expression" and current.named_children:
            current = current.named_children[0]
        operator = current.child_by_field_name("operator") if current.type == "binary_expression" else None
        if operator is not None and _text(operator) == "&&":
            conjuncts += [current.child_by_field_name("left"), current.child_by_field_name("right")]
            continue
        flat = _flat(current)
        p = re.escape(parameter)
        exact = re.fullmatch(rf'{p}\.Namespace=="([\w.]+)"|"([\w.]+)"=={p}\.Namespace', flat)
        if exact is not None:
            found = (exact.group(1) or exact.group(2), True)
            continue
        prefix = re.fullmatch(
            rf'{p}\.Namespace[!?]?\.StartsWith\("([\w.]+)"(?:,(?:System\.)?StringComparison\.Ordinal)?\)', flat
        )
        if prefix is not None and found is None:
            found = (prefix.group(1), False)
    return found


def _in_namespace(repo_dir: str, name: str, exact: bool) -> frozenset[str]:
    """Every type the checkout's C# declares (nested ones included) in
    namespace ``name``, or in one whose name starts with ``name``."""
    found = set()
    for namespace, declared in _namespaced_types(repo_dir):
        if namespace == name if exact else namespace.startswith(name):
            found.add(declared)
    return frozenset(found)


_HEAD = re.compile(r"\b(?:class|record|struct|interface|enum)\s+@?(\w+)")
_NAMESPACE = re.compile(r"(?<![\w.])namespace\s+([\w.]+)")


def _namespaced_types(repo_dir: str) -> list[tuple[str, str]]:
    """``(namespace, type)`` for every type head in the checkout's C#. A
    file with one namespace declaration gives it to every head; a file with
    more is parsed; a file that cannot be read or parsed gives its heads to
    every namespace (``"*"`` matches anything)."""
    memo = source_index.run_memo("cs_type_sets.namespaced_types")
    key = source_index.checkout_root(repo_dir)
    if memo is not None and key in memo:
        return memo[key]
    from flag_cleanup import wrapper_csharp

    found: list[tuple[str, str]] = []
    for file in source_index.files(repo_dir, (".cs",), with_ignored=True):
        try:
            text = Path(file.path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        heads = _HEAD.findall(text)
        if not heads:
            continue
        namespaces = _NAMESPACE.findall(text)
        if len(namespaces) == 1:
            found += [(namespaces[0], h) for h in heads]
            continue
        if not namespaces:
            found += [("", h) for h in heads]
            continue
        root = wrapper_csharp.parse(text)
        if root.has_error:
            found += [(n, h) for n in namespaces for h in heads]
            continue
        for node in _walk(root):
            if node.type not in ("class_declaration", "record_declaration", "struct_declaration",
                                 "interface_declaration", "enum_declaration"):
                continue
            parts = []
            current = node.parent
            while current is not None:
                if current.type in ("namespace_declaration", "file_scoped_namespace_declaration"):
                    parts.append(_flat(current.child_by_field_name("name")))
                current = current.parent
            found.append((".".join(reversed(parts)), _text(node.child_by_field_name("name"))))
    if memo is not None:
        memo[key] = found
    return found


def declaring_files(repo_dir: str) -> dict[str, list[str]]:
    """For each type name a head of the checkout's C# spells, the files
    spelling one (a file that cannot be read is in every list under
    ``"*"``)."""
    memo = source_index.run_memo("cs_type_sets.declaring_files")
    key = source_index.checkout_root(repo_dir)
    if memo is not None and key in memo:
        return memo[key]
    found: dict[str, list[str]] = {}
    for file in source_index.files(repo_dir, (".cs",), with_ignored=True):
        try:
            text = Path(file.path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            found.setdefault("*", []).append(str(file.path))
            continue
        for name in set(_HEAD.findall(text)):
            found.setdefault(name, []).append(str(file.path))
    if memo is not None:
        memo[key] = found
    return found


def _declared_once(repo_dir: str, name: str) -> bool:
    return sum(1 for _, declared in _namespaced_types(repo_dir) if declared == name) == 1


def _declares_method(repo_dir: str, name: str) -> bool:
    """Whether the checkout's C# spells ``name(`` other than as a member
    access: a method of its own of that name (or a file that cannot be read)."""
    pattern = re.compile(rf"(?<![.\w]){re.escape(name)}\s*(?:<[^<>()]*>)?\s*\(")
    for file in source_index.files(repo_dir, (".cs",), with_ignored=True):
        try:
            if pattern.search(Path(file.path).read_text(encoding="utf-8", errors="replace")):
                return True
        except OSError:
            return True
    return False


def _type_set(node: Node, name: str) -> frozenset[str] | None:
    """The ``typeof`` entries of a ``private readonly`` field ``name`` of
    ``node``'s class, when its initializer holds only those and the class
    mentions it nowhere but there, as a ``Contains`` receiver and as an
    ``Except`` argument: nothing adds to it or replaces an entry."""
    owner = node
    while owner is not None and owner.type not in ("class_declaration", "record_declaration", "struct_declaration"):
        owner = owner.parent
    if owner is None or not re.fullmatch(r"@?\w+", name):
        return None
    name = name.lstrip("@")
    body = owner.child_by_field_name("body")
    listed = None
    for member in body.named_children if body is not None else ():
        if member.type != "field_declaration":
            continue
        for declarator in (d for c in member.named_children if c.type == "variable_declaration"
                           for d in c.named_children if d.type == "variable_declarator"):
            if _text(declarator.child_by_field_name("name")).lstrip("@") != name:
                continue
            modifiers = {_text(c) for c in member.children if c.type == "modifier"}
            if not {"private", "readonly"} <= modifiers or listed is not None:
                return None
            initial = _flat(declarator)[len(_text(declarator.child_by_field_name("name"))):]
            entries = re.fullmatch(
                r"=(?:new(?:[\w.<>]+)?(?:\[\])?(?:\(\))?)?[\[{]((?:typeof\([\w.]+\),?)+)[\]}]", initial
            )
            if entries is None:
                return None
            listed = frozenset(t.rsplit(".", 1)[-1] for t in re.findall(r"typeof\(([\w.]+)\)", entries.group(1)))
    if listed is None:
        return None
    for mention in _walk(owner):
        if mention.type != "identifier" or _text(mention).lstrip("@") != name:
            continue
        parent = mention.parent
        if parent is not None and parent.type == "variable_declarator" and parent.child_by_field_name("name") == mention:
            continue
        if parent is not None and parent.type == "member_access_expression" and parent.child_by_field_name(
            "expression"
        ) == mention and _text(parent.child_by_field_name("name")) == "Contains" and parent.parent is not None \
                and parent.parent.type == "invocation_expression":
            continue
        call = parent.parent.parent if parent is not None and parent.type == "argument" and parent.parent is not None else None
        if call is not None and call.type == "invocation_expression" and len(parent.parent.named_children) == 1:
            function = call.child_by_field_name("function")
            if function is not None and function.type == "member_access_expression" and _base_name(
                function.child_by_field_name("name")
            ) == "Except":
                continue
        return None
    return listed


# --- names -----------------------------------------------------------------


def _scope(node: Node) -> Node | None:
    current = node.parent
    while current is not None and current.type != "method_declaration":
        if current.type in ("local_function_statement", "constructor_declaration", "property_declaration",
                            "accessor_declaration", "anonymous_method_expression"):
            return None
        current = current.parent
    return current


def _identifier(node: Node, repo_dir: str, path: tuple) -> _Types | None:
    name = _text(node).lstrip("@")
    # A lambda's parameter: an element of the sequence the lambda is called on.
    current = node.parent
    while current is not None and current.type != "method_declaration":
        if current.type == "lambda_expression":
            parameters = current.child_by_field_name("parameters")
            names = re.findall(r"\w+", _flat(parameters)) if parameters is not None else []
            if name in names:
                if len(names) != 1 or _flat(parameters).strip("()") != name:
                    return None
                return _lambda_source(current, repo_dir, path)
        if current.type in ("local_function_statement", "anonymous_method_expression"):
            parameters = current.child_by_field_name("parameters")
            if parameters is not None and name in re.findall(r"\w+", _flat(parameters)):
                return None
        current = current.parent
    method = current
    if method is None or _scope(node) is None:
        return None
    bindings = _bindings(method, name)
    if len(bindings) != 1:
        return None
    binding = bindings[0]
    if binding.type == "variable_declarator":
        if _written(method, name):
            return None
        values = [c for c in binding.named_children if c != binding.child_by_field_name("name")
                  and c.type != "bracketed_argument_list"]
        value = values[-1] if values else None
        if not _single(value) and not _contents_fixed(method, name, binding):
            return None
        return _types(value, repo_dir, path)
    if binding.type == "foreach_statement":
        return _types(binding.child_by_field_name("right"), repo_dir, path)
    if binding.type == "parameter" and binding.parent is not None and binding.parent.parent == method:
        if _written(method, name):
            return None
        if not re.fullmatch(_SINGLE_TYPE, _flat(binding.child_by_field_name("type"))) and not _contents_fixed(
            method, name, binding
        ):
            return None
        index = [p for p in binding.parent.named_children if p.type == "parameter"].index(binding)
        return _parameter(method, index, repo_dir, path)
    return None


def _lambda_source(lambda_: Node, repo_dir: str, path: tuple) -> _Types | None:
    argument = lambda_.parent
    arguments = argument.parent if argument is not None and argument.type == "argument" else None
    call = arguments.parent if arguments is not None else None
    if call is None or call.type != "invocation_expression":
        return None
    function = call.child_by_field_name("function")
    if function is None or function.type != "member_access_expression":
        return None
    if _base_name(function.child_by_field_name("name")) not in _ELEMENT_LAMBDAS:
        return None
    found = _types(function.child_by_field_name("expression"), repo_dir, path)
    return found if found is not None and found.names is not None else None


def _bindings(method: Node, name: str) -> list[Node]:
    """Every node of ``method`` that binds ``name``."""
    found = []
    for node in _walk(method):
        if node.type in ("variable_declarator", "parameter", "catch_declaration", "local_function_statement"):
            if _text(node.child_by_field_name("name")).lstrip("@") == name:
                found.append(node)
        elif node.type == "foreach_statement":
            left = node.child_by_field_name("left")
            if left is not None and _text(left).lstrip("@") == name:
                found.append(node)
            elif left is not None and left.type != "identifier" and name in re.findall(r"\w+", _flat(left)):
                found.append(left)
        elif node.type in ("single_variable_designation",) and _text(node).lstrip("@") == name:
            found.append(node)
        elif node.type == "lambda_expression":
            parameters = node.child_by_field_name("parameters")
            if parameters is not None and name in re.findall(r"\w+", _flat(parameters)):
                found.append(node)
    return found


#: Calls of a closed read-only list: each leaves its receiver's contents as
#: they were. ``Cast`` may hand back its receiver itself, so its result
#: is held to the same rule (:func:`_consumed`).
_READS = frozenset({
    "Where", "Select", "SelectMany", "Any", "All", "First", "FirstOrDefault", "Single", "SingleOrDefault",
    "Count", "Contains", "ToArray", "ToList", "OfType", "Cast", "Concat",
})
_ALIASING_READS = frozenset({"Cast"})
#: Singular reflection values (a ``Type`` or a member): no contents to write.
_SINGLE_TYPE = r"(?:global::)?(?:System\.(?:Reflection\.)?)?(?:Type|TypeInfo|MemberInfo|MethodInfo|MethodBase|" \
               r"PropertyInfo|FieldInfo|EventInfo|ConstructorInfo)\??"
_SINGULAR_CALLS = frozenset({"GetMethod", "GetProperty", "GetField", "GetEvent", "GetConstructor",
                             "GetRuntimeMethod", "GetRuntimeProperty", "GetTypeInfo", "GetDeclaredMethod",
                             "GetDeclaredProperty", "First", "FirstOrDefault", "Single", "SingleOrDefault",
                             "Last", "LastOrDefault", "ElementAt", "ElementAtOrDefault"})


def _single(value: Node | None) -> bool:
    """Whether the initializer ``value`` is one type or member, not a
    collection: ``typeof(C)``, a relative of one, or a singular lookup or
    element of a resolved receiver (whose own elements are flat,
    :func:`_flat_elements`)."""
    while value is not None and value.type in ("parenthesized_expression", "cast_expression"):
        value = value.child_by_field_name("value") if value.type == "cast_expression" else (
            value.named_children[0] if value.named_children else None)
    if value is None:
        return False
    if value.type == "typeof_expression":
        return True
    if value.type == "member_access_expression":
        return _text(value.child_by_field_name("name")) in ("BaseType", "DeclaringType", "ReflectedType")
    if value.type == "invocation_expression":
        function = value.child_by_field_name("function")
        return function is not None and function.type == "member_access_expression" and _base_name(
            function.child_by_field_name("name")) in _SINGULAR_CALLS
    return False


def _contents_fixed(method: Node, name: str, binding: Node) -> bool:
    """Whether the collection ``name`` (a local or parameter of ``method``)
    keeps the contents it started with, read in full by whoever resolves
    it. Closed: every mention is the source of a ``foreach`` (not by
    ``ref``), the receiver of a call of :data:`_READS` (a ``Concat``
    argument too), or of ``Length``/``Count``/``LongLength``; anything else
    (an element access read or written, another call, an assignment to
    another variable, an argument, a capture doing anything else) may write
    or alias its contents. A local's initializer must hold no nested
    collection, whose contents a ``foreach`` variable could write."""
    if binding.type == "variable_declarator":
        values = [c for c in binding.named_children if c != binding.child_by_field_name("name")]
        if values and not _flat_elements(values[-1]):
            return False
    for node in _walk(method):
        if node.type != "identifier" or _text(node).lstrip("@") != name or node == binding.child_by_field_name("name"):
            continue
        parent = node.parent
        if parent is not None and parent.type == "member_access_expression" \
                and parent.child_by_field_name("name") == node:
            continue  # ``x.name``: a member, not the variable
        if not _fixed_mention(node):
            return False
    return True


def _fixed_mention(node: Node) -> bool:
    parent = node.parent
    if parent is None:
        return False
    if parent.type == "foreach_statement" and parent.child_by_field_name("right") == node:
        return not re.match(r"\s*\(?\s*ref\b", _text(parent)[len("foreach"):].lstrip(" ("))
    if parent.type == "argument" and not {_text(c) for c in parent.children if not c.is_named}:
        call = parent.parent.parent if parent.parent is not None else None
        function = call.child_by_field_name("function") if call is not None and call.type == "invocation_expression" \
            else None
        return function is not None and function.type == "member_access_expression" \
            and _base_name(function.child_by_field_name("name")) == "Concat" and _consumed(call)
    if parent.type == "member_access_expression" and parent.child_by_field_name("expression") == node:
        member = _base_name(parent.child_by_field_name("name"))
        call = parent.parent
        if call is not None and call.type == "invocation_expression" and call.child_by_field_name("function") == parent:
            return member in _READS and (member not in _ALIASING_READS or _consumed(call))
        if member in ("Length", "Count", "LongLength"):
            return not (call is not None and call.type == "assignment_expression"
                        and call.child_by_field_name("left") == parent)
    return False


def _consumed(call: Node) -> bool:
    """Whether a call's result, which may be its receiver itself, is only
    iterated or read again by :data:`_READS`; a call whose result is a new
    sequence or a single element needs nothing more."""
    function = call.child_by_field_name("function")
    member = _base_name(function.child_by_field_name("name")) if function is not None else ""
    if member not in _ALIASING_READS and member != "Concat":
        return True
    return _fixed_mention(call)


def _flat_elements(value: Node) -> bool:
    """Whether no element of an array, collection expression or collection
    initializer is itself a collection created in place."""
    for node in _walk(value):
        if node == value or node.type == "initializer_expression" and node.parent == value:
            continue  # the collection itself, and its own initializer
        if node.type in ("array_creation_expression", "implicit_array_creation_expression", "collection_expression",
                         "initializer_expression", "object_creation_expression",
                         "implicit_object_creation_expression", "stackalloc_array_creation_expression"):
            return False
    return True


def _written(method: Node, name: str) -> bool:
    from flag_cleanup.cs_gate_tests import _reassigned

    return _reassigned(method, name)


def _attribute_name(spelled: str) -> str:
    simple = spelled.rsplit(".", 1)[-1]
    return simple[: -len("Attribute")] if simple.endswith("Attribute") and simple != "Attribute" else simple


def _parameter(method: Node, index: int, repo_dir: str, path: tuple) -> _Types | None:
    key = (method.start_byte, method.end_byte, _text(method.child_by_field_name("name")), index)
    if key in path:
        return None
    path = path + (key,)
    attributes = [a for lst in method.named_children if lst.type == "attribute_list" for a in lst.named_children
                  if a.type == "attribute"]
    names = [_attribute_name(_text(a.child_by_field_name("name"))) for a in attributes]
    data = [a for a, n in zip(attributes, names) if n not in _TEST_MARKERS]
    if any(n in ("Theory", "TestCase", "TestCaseSource", "DataTestMethod", "MemberData", "ClassData", "InlineData",
                 "DataRow", "Test") for n in names):
        if not data:
            return None
        result = _Types(frozenset())
        for attribute, name in ((a, _attribute_name(_text(a.child_by_field_name("name")))) for a in data):
            found = _data(method, attribute, name, index, repo_dir, path)
            if found is None:
                return None
            result = result.union(found)
        return result
    if data:
        return None
    return _callers(method, index, repo_dir, path)


def _attribute_arguments(attribute: Node) -> list[Node]:
    arguments = next((c for c in attribute.named_children if c.type == "attribute_argument_list"), None)
    return [a for a in arguments.named_children if a.type == "attribute_argument"] if arguments is not None else []


def _data(method: Node, attribute: Node, name: str, index: int, repo_dir: str, path: tuple) -> _Types | None:
    given = _attribute_arguments(attribute)
    if name in _ROW_ATTRIBUTES:
        if any(a.child_by_field_name("name") is not None or re.match(r"\w+\s*[:=]", _text(a)) for a in given):
            return None
        if len(given) <= index:
            return None
        return _types(given[index].named_children[-1] if given[index].named_children else None, repo_dir, path)
    if name in ("MemberData", "TestCaseSource"):
        if len(given) != 1:
            return None
        spelled = _flat(given[0])
        member = re.fullmatch(r'nameof\((?:\w+\.)?(\w+)\)|"(\w+)"', spelled)
        if member is None:
            return None
        return _member_rows(method, member.group(1) or member.group(2), index, name == "TestCaseSource",
                            repo_dir, path)
    if name == "ClassData":
        if len(given) != 1:
            return None
        typed = re.fullmatch(r"typeof\(([\w.]+)\)", _flat(given[0]))
        return _class_rows(typed.group(1).rsplit(".", 1)[-1], index, repo_dir, path) if typed else None
    return None


def _member_rows(method: Node, member: str, index: int, values: bool, repo_dir: str, path: tuple) -> _Types | None:
    owner = method.parent
    while owner is not None and owner.type not in ("class_declaration", "record_declaration", "struct_declaration"):
        owner = owner.parent
    body = owner.child_by_field_name("body") if owner is not None else None
    if body is None or "partial" in {_text(c) for c in owner.children if c.type == "modifier"}:
        return None
    one = len([p for p in (method.child_by_field_name("parameters") or method).named_children
               if p.type == "parameter"]) == 1
    found = [m for m in body.named_children if _text(m.child_by_field_name("name")) == member
             or (m.type == "field_declaration" and any(
                 _text(d.child_by_field_name("name")) == member for c in m.named_children
                 if c.type == "variable_declaration" for d in c.named_children if d.type == "variable_declarator"))]
    if len(found) != 1:
        return None
    declared = found[0]
    returned: list[Node] = []
    if declared.type == "method_declaration":
        parameters = declared.child_by_field_name("parameters")
        if parameters is not None and parameters.named_children:
            return None
        returned = _returns(declared)
    elif declared.type == "property_declaration":
        returned = _returns(declared)
    elif declared.type == "field_declaration":
        modifiers = {_text(c) for c in declared.children if c.type == "modifier"}
        if "readonly" not in modifiers:
            return None
        returned = [v for c in declared.named_children if c.type == "variable_declaration" for d in c.named_children
                    if d.type == "variable_declarator" for v in d.named_children[1:]]
    if not returned:
        return None
    result = _Types(frozenset())
    for value in returned:
        found_rows = _rows(value, index, one and values, repo_dir, path)
        if found_rows is None:
            return None
        result = result.union(found_rows)
    return result


def _returns(declared: Node) -> list[Node]:
    """The values a method or property returns: its ``=>`` body, or every
    ``return``/``yield return``; empty when it has none or a ``yield``
    rows-by-rows loop."""
    arrow = next((c for c in _walk(declared) if c.type == "arrow_expression_clause"), None)
    if arrow is not None and arrow.parent == declared:
        return arrow.named_children[-1:]
    values = []
    for node in _walk(declared):
        if node.type in ("return_statement", "yield_statement") and node.named_children:
            if node.type == "yield_statement" and _text(node).startswith("yield break"):
                continue
            values.append(node.named_children[-1])
    return values


def _rows(value: Node, index: int, values: bool, repo_dir: str, path: tuple) -> _Types | None:
    """The types the ``index``th column of the rows ``value`` holds."""
    while value.type == "parenthesized_expression" and value.named_children:
        value = value.named_children[0]
    if value.type == "invocation_expression":
        function = value.child_by_field_name("function")
        if function is not None and function.type == "member_access_expression" and _base_name(
            function.child_by_field_name("name")
        ) == "Select":
            arguments = [a for a in value.child_by_field_name("arguments").named_children if a.type == "argument"]
            lambda_ = arguments[0].named_children[-1] if len(arguments) == 1 and arguments[0].named_children else None
            if lambda_ is not None and lambda_.type == "lambda_expression":
                parameter = _flat(lambda_.child_by_field_name("parameters")).strip("()")
                column = _column(lambda_.child_by_field_name("body"), index)
                if column is not None and re.sub(r"^\(object\??\)", "", _flat(column)) == parameter:
                    found = _types(function.child_by_field_name("expression"), repo_dir, path)
                    return found if found is not None and found.names is not None else None
                return None
    if value.type in ("array_creation_expression", "implicit_array_creation_expression", "collection_expression",
                      "object_creation_expression", "implicit_object_creation_expression"):
        typed = _flat(value.child_by_field_name("type"))
        theory = typed.startswith("TheoryData<") or typed.startswith("Xunit.TheoryData<") or (
            value.type == "implicit_object_creation_expression" and values is False and index == 0
            and _theory_typed(value)
        )
        initializer = value if value.type == "collection_expression" else next(
            (c for c in value.named_children if c.type in ("initializer_expression",)), None
        )
        if initializer is None:
            return None
        result = _Types(frozenset())
        for element in initializer.named_children:
            if element.type == "collection_element":
                element = element.named_children[-1] if element.named_children else element
                if element.type == "expression_element":
                    element = element.named_children[-1] if element.named_children else element
            if theory and element.type != "initializer_expression":
                found = _types(element, repo_dir, path) if index == 0 else None
            else:
                column = _column(element, index)
                found = _types(column, repo_dir, path) if column is not None else None
            if found is None:
                return None
            result = result.union(found)
        return result
    if value.type == "identifier":
        found = _identifier_rows(value, index, values, repo_dir, path)
        if found is not None:
            return found
    if values:
        found = _types(value, repo_dir, path)
        return found if found is not None and found.names is not None else None
    return None


def _theory_typed(value: Node) -> bool:
    current = value.parent
    while current is not None and current.type not in ("method_declaration", "property_declaration",
                                                        "field_declaration"):
        current = current.parent
    if current is None:
        return False
    typed = current.child_by_field_name("returns") or current.child_by_field_name("type")
    if typed is None and current.type == "field_declaration":
        declaration = next((c for c in current.named_children if c.type == "variable_declaration"), None)
        typed = declaration.child_by_field_name("type") if declaration is not None else None
    return _flat(typed).split("<", 1)[0].rsplit(".", 1)[-1] == "TheoryData"


def _identifier_rows(value: Node, index: int, values: bool, repo_dir: str, path: tuple) -> _Types | None:
    method = _scope(value)
    if method is None:
        return None
    name = _text(value).lstrip("@")
    bindings = _bindings(method, name)
    if len(bindings) != 1 or bindings[0].type != "variable_declarator" or _written(method, name):
        return None
    if re.search(rf"(?<![\w.@]){re.escape(name)}\s*\.\s*(?:Add|AddRange|Insert|Remove|Clear)\s*\(", _text(method)):
        return None
    initial = [c for c in bindings[0].named_children if c != bindings[0].child_by_field_name("name")]
    return _rows(initial[-1], index, values, repo_dir, path) if initial else None


def _column(row: Node | None, index: int) -> Node | None:
    """The ``index``th value of a row ``new object[] { … }``, ``new[] { … }``,
    ``[ … ]`` or ``{ … }``."""
    if row is None:
        return None
    if row.type in ("array_creation_expression", "implicit_array_creation_expression"):
        row = next((c for c in row.named_children if c.type == "initializer_expression"), None)
    if row is None or row.type not in ("initializer_expression", "collection_expression"):
        return None
    elements = row.named_children
    if len(elements) <= index:
        return None
    element = elements[index]
    while element.type in ("collection_element", "expression_element") and element.named_children:
        element = element.named_children[-1]
    return element


def _class_rows(name: str, index: int, repo_dir: str, path: tuple) -> _Types | None:
    """Rows of ``[ClassData(typeof(D))]``: ``D`` a ``TheoryData<…>`` whose
    constructors only call ``Add`` with resolved values."""
    from flag_cleanup import wrapper_csharp

    head = re.compile(rf"\b(?:class|record)\s+@?{re.escape(name)}\b")
    result = _Types(frozenset())
    parts = 0
    for file in source_index.files(repo_dir, (".cs",), with_ignored=True):
        try:
            text = Path(file.path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        if not head.search(text):
            continue
        root = wrapper_csharp.parse(text)
        if root.has_error:
            return None
        for node in _walk(root):
            if node.type not in ("class_declaration", "record_declaration") or _text(
                node.child_by_field_name("name")
            ) != name:
                continue
            parts += 1
            bases = next((c for c in node.named_children if c.type == "base_list"), None)
            if bases is None or not re.fullmatch(r":(?:Xunit\.)?TheoryData<[^<>]*>", _flat(bases)):
                return None
            body = node.child_by_field_name("body")
            for member in body.named_children if body is not None else ():
                if member.type != "constructor_declaration":
                    return None
                block = member.child_by_field_name("body")
                for statement in block.named_children if block is not None else ():
                    call = statement.named_children[0] if statement.type == "expression_statement" else None
                    if call is None or call.type != "invocation_expression" or _flat(
                        call.child_by_field_name("function")
                    ) not in ("Add", "this.Add"):
                        return None
                    arguments = [a for a in call.child_by_field_name("arguments").named_children
                                 if a.type == "argument"]
                    if len(arguments) <= index:
                        return None
                    found = _types(arguments[index], repo_dir, path)
                    if found is None:
                        return None
                    result = result.union(found)
    return result if parts == 1 else None


# --- callers ---------------------------------------------------------------


def _callers(method: Node, index: int, repo_dir: str, path: tuple) -> _Types | None:
    from flag_cleanup import wrapper_csharp

    name = _text(method.child_by_field_name("name"))
    modifiers = {_text(c) for c in method.children if c.type == "modifier"}
    if modifiers & {"virtual", "abstract", "override", "extern", "partial"}:
        return None
    parameters = [p for p in method.child_by_field_name("parameters").named_children if p.type == "parameter"]
    if any(re.match(r"(?:this|params|ref|out)\b", _text(p)) or "=" in _text(p) for p in parameters):
        return None
    owner = method.parent
    while owner is not None and owner.type not in ("class_declaration", "record_declaration", "struct_declaration"):
        if owner.type == "interface_declaration":
            return None
        owner = owner.parent
    if owner is None:
        return None
    word = re.compile(rf"(?<![\w@]){re.escape(name)}(?!\w)")
    for file in source_index.files(repo_dir, (".razor", ".cshtml"), with_ignored=True):
        try:
            if word.search(Path(file.path).read_text(encoding="utf-8", errors="replace")):
                return None
        except OSError:
            return None
    declarations = 0
    result = _Types(frozenset())
    for file in source_index.files(repo_dir, (".cs",), with_ignored=True):
        try:
            text = Path(file.path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        if not word.search(text):
            continue
        root = wrapper_csharp.parse(text)
        if root.has_error:
            return None
        for node in _walk(root):
            if node.type in ("string_literal", "verbatim_string_literal", "raw_string_literal", "interpolated_string_expression"):
                if word.search(_text(node)) and _flat(node).strip('@"$') == name:
                    return None
                continue
            if node.type != "identifier" or _text(node).lstrip("@") != name:
                continue
            parent = node.parent
            if parent is not None and parent.type in ("method_declaration", "local_function_statement") and \
                    parent.child_by_field_name("name") == node:
                declarations += 1
                if parent.type != "method_declaration" or declarations > 1:
                    return None
                continue
            target = node
            if parent is not None and parent.type == "generic_name":
                target, parent = parent, parent.parent
            if parent is not None and parent.type == "member_access_expression" and parent.child_by_field_name("name") == target:
                target, parent = parent, parent.parent
            if parent is None or parent.type != "invocation_expression" or parent.child_by_field_name("function") != target:
                return None
            arguments = [a for a in parent.child_by_field_name("arguments").named_children if a.type == "argument"]
            if len(arguments) != len(parameters) or any(a.child_by_field_name("name") is not None for a in arguments):
                return None
            found = _types(arguments[index], repo_dir, path)
            if found is None or found.names is None:
                return None
            result = result.union(found)
    return result if declarations == 1 else None
