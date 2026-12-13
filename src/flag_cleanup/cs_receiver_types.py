"""Whether a C# call's receiver is proven to be of a type that holds no SDK read.

A call named like an SDK's read (``GetValue``, ``IsEnabled``, ``IsOn`` …) may
be that read unless its receiver's static type is proven one of these:

* **A platform, Azure SDK or test-library type** (:data:`_FOUNDATION`, less
  every flag SDK's origin namespace and those inside it): a name qualified
  with such a namespace, a keyword type, an array, or a value only
  reflection gives (``typeof(…)``, ``x.GetType()``, a ``Type``'s
  ``GetProperties()``/``GetProperty(…)`` and kin, ``Enum.GetValues``).
* **A simple name in a file that brings no other namespace into scope.**
  The namespaces in scope are the file's ``using``s (``extern alias``
  qualifiers stripped; a ``using static`` counts as its type's namespace),
  every ``global using`` of the checkout, every MSBuild ``<Using>`` item,
  and every namespace enclosing the file's ``namespace`` declarations. One
  that is neither a platform namespace nor the checkout's (declared by it,
  or a dotted prefix of one it declares) leaves every simple name unproven.
  So a simple name binds to a platform type or a type of the checkout; if the
  checkout declares it, that type must be proven too.
* **A type of the checkout**, every base of which is proven the same way,
  and every type of the checkout deriving from or implementing it too. A
  class deriving from an SDK's client could otherwise answer a call through
  an interface of the checkout.

The receiver is typed only through what the compiler fixes from source: a
local's written type or its ``var`` initializer, a ``foreach`` variable's
collection, a parameter, a field or property of the enclosing type, a cast,
an ``as``, and a lambda parameter of a LINQ call (``Where``, ``Select`` …)
on a sequence whose element type is known. A LINQ call counts only if
neither the checkout nor a namespace the file brings into scope may declare
an extension method of its name. A type parameter, ``object``, ``dynamic``,
an alias of something unproven, a value returned by any other method, and
anything else is not proven. Any ``.cs`` or project file the checkout cannot
read or parse leaves every receiver unproven.

Residual risk: a package type declared in the global namespace, in a
platform namespace, or in a namespace of the checkout's.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterator
from pathlib import Path

from tree_sitter import Node

from flag_cleanup import source_index

#: Namespace roots of the platform, of Microsoft's Azure SDK and of the
#: general test libraries; never a flag SDK's origin namespace or one inside
#: it (:func:`_foundation`).
_FOUNDATION = ("System", "Microsoft", "Azure", "Xunit", "NUnit", "NSubstitute", "Moq", "FakeItEasy", "AutoFixture",
               "FluentAssertions", "Shouldly")
#: Keywords naming a platform type.
_PREDEFINED = frozenset({
    "string", "bool", "byte", "sbyte", "char", "decimal", "double", "float", "int", "uint", "long", "ulong",
    "short", "ushort", "nint", "nuint",
})
#: ``Type`` members returning an array of reflection objects, one, or a ``Type``.
_TYPE_SEQUENCES = frozenset({
    "GetProperties", "GetFields", "GetMethods", "GetMembers", "GetInterfaces", "GetNestedTypes", "GetConstructors",
    "GetEvents", "GetGenericArguments",
})
_TYPE_SINGLES = frozenset({
    "GetProperty", "GetField", "GetMethod", "GetInterface", "GetNestedType", "GetConstructor", "GetEvent",
})
_TYPE_TYPES = frozenset({"GetElementType", "GetGenericTypeDefinition", "GetType"})
#: LINQ calls whose result keeps the element type, and those answering one element.
_KEEPS = frozenset({
    "Where", "OrderBy", "OrderByDescending", "ThenBy", "ThenByDescending", "Skip", "Take", "SkipWhile",
    "TakeWhile", "Distinct", "Reverse", "AsEnumerable", "ToList", "ToArray",
})
_ELEMENT = frozenset({
    "First", "FirstOrDefault", "Single", "SingleOrDefault", "Last", "LastOrDefault", "ElementAt",
    "ElementAtOrDefault",
})
#: LINQ calls whose lambda's parameter is an element of the receiver.
_OVER_ELEMENTS = _KEEPS | _ELEMENT | frozenset({
    "Select", "SelectMany", "Any", "All", "Count", "Sum", "Max", "Min", "ToDictionary", "GroupBy", "ToLookup",
})
#: Generic collections of the platform whose one type argument is their element.
_COLLECTIONS = frozenset({
    "IEnumerable", "ICollection", "IList", "IReadOnlyCollection", "IReadOnlyList", "List", "HashSet", "ISet",
    "IOrderedEnumerable", "Queue", "Stack", "LinkedList", "SortedSet", "ImmutableArray", "ImmutableList",
})
_TYPE_HEAD = re.compile(
    r"\b(?:class|interface|record|struct)\s+@?(\w+)\s*(?:<[^<>{};]*>)?\s*(?:\([^(){};]*\))?\s*"
    r"(?::\s*([^{;]*?))?\s*(?:\bwhere\b[^{;]*)?[{;]"
)
#: A ``using`` directive: ``static``, an alias's name, and its target. Read
#: anywhere in the text (one in a string or comment only adds to the scope).
_USING = re.compile(r"using\s+(?:(static)\s+)?(?:@?(\w+)\s*=\s*)?(?:global::|@?\w+::)?(\w[\w.]*(?:\s*<[^;]*>)?)\s*;")
_NAMESPACE = re.compile(r"namespace\s+([\w.]+)")
_GLOBAL_BEFORE = re.compile(r"global\s*$")


def _free(text: str, at: int) -> bool:
    """Whether the keyword matched at ``at`` stands as a word of its own."""
    return at == 0 or not (text[at - 1].isalnum() or text[at - 1] in "_.@")

#: Inferred types: ``System.Type``, some other platform type, a platform
#: sequence ``("sequence", element)``, a type as written ``("written", text, at)``.
_TYPE = ("type",)
_PLATFORM = ("platform",)


def _sdk_origins() -> frozenset[str]:
    from flag_cleanup import sdk_signatures

    return frozenset(o for read in sdk_signatures.CSHARP for o in read.origins) | {"OpenFeature"}


def _within(namespace: str, root: str) -> bool:
    return namespace == root or namespace.startswith(root + ".")


def _foundation(namespace: str) -> bool:
    """Whether ``namespace`` is under a foundation root and not under any
    flag SDK's origin namespace (one may live under ``Microsoft.*``)."""
    return any(_within(namespace, root) for root in _FOUNDATION) and not any(
        _within(namespace, origin) for origin in _sdk_origins()
    )


def _text(node: Node | None) -> str:
    return node.text.decode("utf-8", "replace") if node is not None else ""


def _split(bases: str) -> list[str]:
    parts, depth, current = [], 0, ""
    for ch in bases:
        depth += (ch == "<") - (ch == ">")
        if ch == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += ch
    return [*parts, current]


def _prefixes(namespace: str) -> Iterator[str]:
    parts = namespace.split(".")
    for end in range(1, len(parts) + 1):
        yield ".".join(parts[:end])


class _Checkout:
    """The checkout's type declarations, namespaces and imports."""

    def __init__(self, repo_dir: str) -> None:
        self.bases: dict[str, list[tuple[list[str], str]]] = {}
        self.derived: dict[str, set[str]] = {}
        self.namespaces: set[str] = set()
        self.global_imports: set[str] = set()
        self.global_aliases: dict[str, str] = {}
        self.imports: dict[str, set[str]] = {}
        self.aliases: dict[str, dict[str, str]] = {}
        self.extensions: set[str] = set()
        self.unreadable = False
        self.declares_get_type = False
        for source in source_index.files(repo_dir, (".cs",), with_ignored=True):
            try:
                text = Path(source.path).read_text(encoding="utf-8", errors="replace")
            except OSError:
                self.unreadable = True
                continue
            path = str(source.path)
            declared = {m.group(1) for m in _NAMESPACE.finditer(text) if _free(text, m.start())}
            self.namespaces |= declared
            own: set[str] = {p for n in declared for p in _prefixes(n)}
            local: dict[str, str] = {}
            for match in _USING.finditer(text):
                if not _free(text, match.start()):
                    continue
                is_global = _GLOBAL_BEFORE.search(text, max(0, match.start() - 16), match.start()) is not None
                _static, alias, target = match.groups()
                if alias is not None:
                    (self.global_aliases if is_global else local)[alias] = target
                else:
                    (self.global_imports if is_global else own).add(re.sub(r"\s+", "", target))
            self.imports[path] = own
            self.aliases[path] = local
            for name, bases in _TYPE_HEAD.findall(text):
                spelled = [
                    re.sub(r"\s+", "", b).split("<", 1)[0].replace("global::", "")
                    for b in _split(re.sub(r"\([^()]*\)", "", bases)) if b.strip()
                ]
                self.bases.setdefault(name, []).append((spelled, path))
                for base in spelled:
                    self.derived.setdefault(base.rpartition(".")[2], set()).add(name)
            if "this" in text:
                self.extensions.update(
                    re.findall(r"\bstatic\b[^;{}()=]*?\b([A-Za-z_]\w*)\s*(?:<[^<>()]*>)?\s*\(\s*this\b", text)
                )
            if "GetType" in text and re.search(r"[\w>\]?]\s+GetType\s*\([^()]*\)\s*(?:\{|=>|where\b)", text):
                self.declares_get_type = True
        items, readable = msbuild_usings(repo_dir)
        self.global_imports |= items
        self.unreadable |= not readable
        self.foreign: dict[str, bool] = {}

    def checkouts(self, namespace: str) -> bool:
        """Whether ``namespace`` is the checkout's: one it declares or a
        dotted prefix of one."""
        return any(n == namespace or n.startswith(namespace + ".") for n in self.namespaces)

    def foreign_scope(self, path: str) -> bool:
        """Whether the file brings a namespace into scope that is neither the
        platform's nor the checkout's."""
        if path not in self.foreign:
            scope = self.imports.get(path)
            self.foreign[path] = scope is None or any(
                not _foundation(n) and not self.checkouts(n) and not self._checkout_type(n)
                for n in scope | self.global_imports
            )
        return self.foreign[path]

    def _checkout_type(self, spelled: str) -> bool:
        """A ``using static`` of a type of the checkout."""
        qualifier, _, name = spelled.rpartition(".")
        return bool(qualifier) and name in self.bases and self.checkouts(qualifier)

    def alias(self, name: str, path: str) -> str | None:
        return self.aliases.get(path, {}).get(name, self.global_aliases.get(name))


def msbuild_usings(repo_dir: str) -> tuple[frozenset[str], bool]:
    """The ``Include`` of every ``<Using>`` item in the checkout's project
    files (``.csproj``, ``.props``, ``.targets``), read as XML whatever the
    attribute order or quoting, and whether every file parsed and every item
    was read exactly. A file with a DTD is not parsed."""
    memo = source_index.run_memo("cs_receiver_types.msbuild_usings")
    key = source_index.checkout_root(repo_dir)
    if memo is not None and key in memo:
        return memo[key]
    found: set[str] = set()
    readable = True
    for source in source_index.files(repo_dir, (".csproj", ".props", ".targets"), with_ignored=True):
        try:
            text = Path(source.path).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError):
            readable = False
            continue
        if "<!DOCTYPE" in text or "<!ENTITY" in text:
            readable = False
            continue
        try:
            root = ElementTree.fromstring(text)
        except (ElementTree.ParseError, ValueError):
            readable = False
            continue
        for element in root.iter():
            if not isinstance(element.tag, str) or element.tag.rsplit("}", 1)[-1].lower() != "using":
                continue
            attributes = {k.lower(): v for k, v in element.attrib.items()}
            include = attributes.get("include")
            if include is None:
                if "remove" not in attributes or "update" in attributes:
                    readable = False
                continue
            include = include.strip()
            if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", include):
                readable = False
                continue
            found.add(include)
    result = (frozenset(found), readable)
    if memo is not None:
        memo[key] = result
    return result


def _checkout(repo_dir: str) -> _Checkout:
    memo = source_index.run_memo("cs_receiver_types.checkout")
    key = source_index.checkout_root(repo_dir)
    if memo is not None and key in memo:
        return memo[key]
    found = _Checkout(repo_dir)
    if memo is not None:
        memo[key] = found
    return found


def proven(receiver: Node | None, path: str, repo_dir: str) -> bool:
    """Whether ``receiver``, an expression in the ``.cs`` file ``path``, is
    proven of a type no SDK read belongs to, as the module states. ``None``
    (a call with no receiver) is never proven."""
    if receiver is None:
        return False
    checkout = _checkout(repo_dir)
    if checkout.unreadable:
        return False
    typed = _infer(receiver, path, checkout, 0)
    if typed is None:
        return False
    if typed[0] in ("type", "platform", "sequence"):
        return True
    return _written_proven(typed[1], typed[2], path, checkout, frozenset())


def _type_parameter(name: str, at: Node | None) -> bool:
    node = at
    while node is not None:
        for child in node.children:
            if child.type == "type_parameter_list" and any(
                _text(p.child_by_field_name("name") or p).strip() == name for p in child.named_children
            ):
                return True
        node = node.parent
    return False


def _written_proven(written: str, at: Node | None, path: str, checkout: _Checkout, seen: frozenset[str]) -> bool:
    spelled = re.sub(r"\s+", "", written)
    spelled = re.sub(r"^(?:global|@?\w+)::", "", spelled).rstrip("?")
    if spelled.endswith("]"):
        return True  # an array: System.Array's members
    if spelled in _PREDEFINED:
        return True
    plain = spelled.split("<", 1)[0]
    if not re.fullmatch(r"@?\w+(?:\.@?\w+)*", plain) or plain in ("object", "dynamic", "var") or plain in seen:
        return False
    qualifier, _, name = plain.rpartition(".")
    if not qualifier:
        if _type_parameter(name, at):
            return False
        target = checkout.alias(name, path)
        if target is not None:
            return _written_proven(target, None, path, checkout, seen | {plain})
        if checkout.foreign_scope(path):
            return False
        return name not in checkout.bases or _declared_proven(name, checkout, seen | {plain})
    if checkout.alias(qualifier.split(".", 1)[0], path) is not None:
        return False
    if _foundation(qualifier):
        return True
    if name in checkout.bases and any(n == qualifier or n.endswith("." + qualifier) for n in checkout.namespaces):
        return _declared_proven(name, checkout, seen | {plain})
    return False


def _declared_proven(name: str, checkout: _Checkout, seen: frozenset[str]) -> bool:
    """Every base of every type of the checkout named ``name`` is proven,
    and so is every type of the checkout deriving from it."""
    for bases, declared in checkout.bases[name]:
        for base in bases:
            if base.rpartition(".")[2] in seen:
                continue
            if not _written_proven(base, None, declared, checkout, seen):
                return False
    for derived in sorted(checkout.derived.get(name, ())):
        if derived not in seen and not _declared_proven(derived, checkout, seen | {derived}):
            return False
    return True


def _as_type(typed: tuple | None, path: str, checkout: _Checkout) -> tuple | None:
    """``typed``, as ``System.Type`` when it is written ``Type``."""
    if typed is not None and typed[0] == "written":
        spelled = re.sub(r"\s+|\?$", "", typed[1]).replace("global::", "")
        if spelled == "System.Type" or (
            spelled == "Type" and checkout.alias("Type", path) is None
            and _written_proven("Type", typed[2], path, checkout, frozenset())
        ):
            return _TYPE
    return typed


def _element(typed: tuple | None, checkout: _Checkout) -> tuple | None:
    """The element type of the sequence ``typed``."""
    if typed is None:
        return None
    if typed[0] == "sequence":
        return typed[1]
    if typed[0] != "written":
        return None
    _kind, written, at = typed
    spelled = re.sub(r"\s+", "", written).replace("global::", "").rstrip("?")
    if spelled.endswith("[]"):
        return ("written", spelled[:-2], at)
    found = re.fullmatch(r"((?:[\w.]+\.)?(\w+))<([^<>,]+)>", spelled)
    if found is None or found.group(2) not in _COLLECTIONS:
        return None
    generic = found.group(1)
    if "." not in generic and found.group(2) in checkout.bases:
        return None
    if "." in generic and not _foundation(generic.rsplit(".", 1)[0]):
        return None
    return ("written", found.group(3), at)


def _infer(node: Node | None, path: str, checkout: _Checkout, depth: int) -> tuple | None:
    """The static type of the expression ``node``, or ``None``."""
    if node is None or depth > 24:
        return None
    kind = node.type
    if kind == "parenthesized_expression" and len(node.named_children) == 1:
        return _infer(node.named_children[0], path, checkout, depth + 1)
    if kind == "postfix_unary_expression" and _text(node).rstrip().endswith("!") and node.named_children:
        return _infer(node.named_children[0], path, checkout, depth + 1)
    if kind == "cast_expression":
        typed = node.child_by_field_name("type")
        return _as_type(("written", _text(typed), node), path, checkout) if typed is not None else None
    if kind == "as_expression":
        typed = node.child_by_field_name("right")
        return _as_type(("written", _text(typed), node), path, checkout) if typed is not None else None
    if kind == "typeof_expression":
        return _TYPE
    if kind == "invocation_expression":
        return _invoked(node, path, checkout, depth)
    if kind == "identifier":
        return _as_type(_bound(node, _text(node), path, checkout, depth), path, checkout)
    if kind == "member_access_expression" and _text(node.child_by_field_name("expression")) == "this":
        return _as_type(_member(node, _text(node.child_by_field_name("name"))), path, checkout)
    return None


def call_parts(call: Node) -> tuple[Node | None, Node | None]:
    """``(receiver, name)`` of a member call ``a.M(…)`` or ``a?.M(…)``."""
    function = call.child_by_field_name("function")
    if function is None:
        return None, None
    if function.type == "member_access_expression":
        return function.child_by_field_name("expression"), function.child_by_field_name("name")
    if function.type == "conditional_access_expression" and len(function.named_children) == 2:
        receiver, binding = function.named_children
        if binding.type == "member_binding_expression" and binding.named_children:
            return receiver, binding.named_children[-1]
    return None, None


def _invoked(call: Node, path: str, checkout: _Checkout, depth: int) -> tuple | None:
    receiver, named = call_parts(call)
    if receiver is None or named is None:
        return None
    generic = named.type == "generic_name"
    method = _text(named.named_children[0]) if generic and named.named_children else _text(named)
    arguments = call.child_by_field_name("arguments")
    given = [a for a in (arguments.named_children if arguments is not None else ()) if a.type == "argument"]
    if method == "GetValues" and re.sub(r"\s+", "", _text(receiver)) in ("Enum", "System.Enum", "global::System.Enum") \
            and "Enum" not in checkout.bases and checkout.alias("Enum", path) is None:
        return _PLATFORM  # an array
    if method == "GetType" and not given and not generic:
        return None if checkout.declares_get_type else _TYPE
    typed = _infer(receiver, path, checkout, depth + 1)
    if typed == _TYPE and not generic:
        if method in _TYPE_SEQUENCES:
            return ("sequence", _PLATFORM)
        if method in _TYPE_SINGLES:
            return _PLATFORM
        if method in _TYPE_TYPES:
            return _TYPE
        return None
    if method in _KEEPS | _ELEMENT and not _linq_shadowed(method, path, checkout):
        element = _element(typed, checkout)
        if element is None:
            return None
        return ("sequence", element) if method in _KEEPS else element
    return None


def _linq_shadowed(method: str, path: str, checkout: _Checkout) -> bool:
    """Whether a LINQ call of that name may bind to another extension method:
    the checkout declares one of the name, or the file brings a namespace of
    neither the platform nor the checkout into scope."""
    return method in checkout.extensions or checkout.foreign_scope(path)


def _member(at: Node, name: str) -> tuple | None:
    """The written type of the field, property or primary constructor
    parameter ``name`` of the type enclosing ``at``, if it declares one."""
    owner = at.parent
    while owner is not None and owner.type not in ("class_declaration", "struct_declaration", "record_declaration"):
        owner = owner.parent
    if owner is None:
        return None
    body = owner.child_by_field_name("body")
    found: list[tuple] = []
    for member in body.named_children if body is not None else ():
        if member.type == "field_declaration":
            for declaration in (c for c in member.named_children if c.type == "variable_declaration"):
                for declarator in (c for c in declaration.named_children if c.type == "variable_declarator"):
                    if _text(declarator.child_by_field_name("name")) == name:
                        found.append(("written", _text(declaration.child_by_field_name("type")), member))
        elif member.type == "property_declaration" and _text(member.child_by_field_name("name")) == name:
            found.append(("written", _text(member.child_by_field_name("type")), member))
    parameters = next((c for c in owner.named_children if c.type == "parameter_list"), None)
    for parameter in (parameters.named_children if parameters is not None else ()):
        if parameter.type == "parameter" and _text(parameter.child_by_field_name("name")) == name:
            found.append(("written", _text(parameter.child_by_field_name("type")), parameter))
    return found[0] if len(found) == 1 else None


def _bound(at: Node, name: str, path: str, checkout: _Checkout, depth: int) -> tuple | None:
    """The type of the nearest binding of ``name`` around ``at``."""
    previous, node = at, at.parent
    while node is not None:
        kind = node.type
        if kind == "lambda_expression":
            parameters = node.child_by_field_name("parameters") or next(
                (c for c in node.named_children if c.type == "implicit_parameter"), None
            )
            if parameters is not None and parameters.type == "implicit_parameter":
                if _text(parameters) == name:
                    return _lambda_element(node, path, checkout, depth)
            elif parameters is not None:
                listed = [p for p in parameters.named_children if p.type == "parameter"]
                for parameter in listed:
                    if _text(parameter.child_by_field_name("name")) == name:
                        typed = parameter.child_by_field_name("type")
                        if typed is not None:
                            return ("written", _text(typed), parameter)
                        return _lambda_element(node, path, checkout, depth) if len(listed) == 1 else None
        elif kind == "foreach_statement" and _text(node.child_by_field_name("left")) == name \
                and previous == node.child_by_field_name("body"):
            typed = node.child_by_field_name("type")
            if typed is None or typed.type == "implicit_type":
                return _element(_infer(node.child_by_field_name("right"), path, checkout, depth + 1), checkout)
            return ("written", _text(typed), node)
        elif kind in ("block", "switch_section"):
            local = _local(node, name)
            if local is not None:
                typed, value, statement = local
                if typed is not None:
                    return ("written", typed, statement)
                return _infer(value, path, checkout, depth + 1) if value is not None else None
            if _binds_otherwise(node, name):
                return None
        elif kind in ("method_declaration", "constructor_declaration", "local_function_statement",
                      "operator_declaration", "conversion_operator_declaration", "indexer_declaration"):
            parameters = node.child_by_field_name("parameters")
            for parameter in (parameters.named_children if parameters is not None else ()):
                if parameter.type == "parameter" and _text(parameter.child_by_field_name("name")) == name:
                    typed = parameter.child_by_field_name("type")
                    return ("written", _text(typed), parameter) if typed is not None else None
        elif kind in ("class_declaration", "struct_declaration", "record_declaration"):
            return _member(previous, name)
        elif kind in ("interface_declaration", "compilation_unit", "global_statement"):
            return None
        previous, node = node, node.parent
    return None


def _local(block: Node, name: str) -> tuple[str | None, Node | None, Node] | None:
    """``(written type or None for var, initializer, statement)`` of the
    local ``name`` a statement of ``block`` declares."""
    for statement in block.named_children:
        if statement.type != "local_declaration_statement":
            continue
        declaration = next((c for c in statement.named_children if c.type == "variable_declaration"), None)
        if declaration is None:
            continue
        for declarator in (c for c in declaration.named_children if c.type == "variable_declarator"):
            if _text(declarator.child_by_field_name("name")) != name:
                continue
            typed = declaration.child_by_field_name("type")
            if typed is not None and typed.type != "implicit_type":
                return _text(typed), None, statement
            values = [c for c in declarator.named_children if c != declarator.child_by_field_name("name")]
            return None, values[0] if len(values) == 1 else None, statement
    return None


def _binds_otherwise(scope: Node, name: str) -> bool:
    """Whether ``name`` is bound anywhere inside ``scope`` other than by a
    local declaration statement: a pattern, an ``out`` variable, a
    deconstruction, a ``for``/``using`` initializer, a catch variable."""
    for node in _descendants(scope):
        if node.type in ("declaration_pattern", "catch_declaration") and _text(node.child_by_field_name("name")) == name:
            return True
        if node.type in ("single_variable_designation", "implicit_parameter") and _text(node) == name:
            return True
        if node.type == "identifier" and node.parent is not None and node.parent.type in (
            "tuple_pattern", "parenthesized_variable_designation"
        ) and _text(node) == name:
            return True
        if node.type in ("for_statement", "using_statement", "fixed_statement") and re.search(
            rf"(?<![\w.])@?{re.escape(name)}\s*=(?!=)", _text(node.child_by_field_name("initializer") or node)[:400]
        ):
            return True
    return False


def _lambda_element(lambda_: Node, path: str, checkout: _Checkout, depth: int) -> tuple | None:
    """The element type a LINQ call hands its lambda ``lambda_``."""
    argument = lambda_.parent
    if argument is None or argument.type != "argument":
        return None
    arguments = argument.parent
    call = arguments.parent if arguments is not None else None
    if call is None or call.type != "invocation_expression":
        return None
    receiver, named = call_parts(call)
    if receiver is None or named is None or named.type != "identifier":
        return None
    method = _text(named)
    if method not in _OVER_ELEMENTS or _linq_shadowed(method, path, checkout):
        return None
    return _element(_infer(receiver, path, checkout, depth + 1), checkout)


def _descendants(node: Node) -> Iterator[Node]:
    stack = list(node.children)
    while stack:
        current = stack.pop()
        yield current
        stack.extend(current.children)
