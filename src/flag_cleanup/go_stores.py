"""Go: two accessor bodies read as a read of their key, whole, or not at all.

Both are judged by their whole body against one fixed shape; anything else in the body,
or any part this cannot follow, leaves the declaration to the ordinary key proof (which
refuses it). :func:`accepts` is asked by :func:`flag_cleanup.key_proof.judge`.

**A PostHog payload read.** The PostHog Go SDK takes the key inside a struct and answers
an ``interface{}``::

    func (p *Flags) IsFlagEnabled(ctx context.Context, flag Flag, distinctID string, groups map[string]string) (bool, error) {
        if p.disabled {
            p.logger.InfoContext(ctx, "posthog is disabled, returning false")
            return false, nil
        }
        var phGroups posthog.Groups
        if len(groups) > 0 {
            phGroups = posthog.NewGroups()
            for groupType, groupKey := range groups {
                phGroups.Set(groupType, groupKey)
            }
        }
        state, err := p.client.IsFeatureEnabled(posthog.FeatureFlagPayload{Key: string(flag), DistinctId: distinctID, Groups: phGroups})
        if err != nil {
            return false, fmt.Errorf("check feature flag: %w", err)
        }
        j, err := json.Marshal(state)
        if err != nil {
            return false, fmt.Errorf("marshal feature flag: %w", err)
        }
        return string(j) == "true", nil
    }

In order, and nothing else:

* any number of kill switches, ``if R.F { <logging calls>; return false, nil }``: ``R`` the
  method's receiver, ``F`` a field of its struct declared ``bool``, the answer ``false``
  (the SDK's off answer, as for a client that cannot evaluate);
* optionally the groups: ``var G posthog.Groups``, then ``G = posthog.NewGroups()`` and
  ``for k, v := range P { G.Set(a, b) }`` (bare, or both inside ``if len(P) > 0 { … }``),
  ``P`` a parameter declared a map of basic types, ``a`` and ``b`` its range variables or
  basic-typed parameters; ``G`` read nowhere but as the payload's ``Groups``;
* the read: ``S, E := R.C.IsFeatureEnabled(posthog.FeatureFlagPayload{…})``, ``C`` a field
  of the receiver's struct declared ``posthog.Client`` (the import of
  ``github.com/posthog/posthog-go``), the payload's fields only ``Key`` (``string(key)``,
  or the key when declared ``string``), ``DistinctId`` (a basic-typed parameter) and
  ``Groups`` (``G``);
* ``if E != nil { return <bool literal>, <E, nil or fmt.Errorf("…", E)> }``;
* ``J, E2 := json.Marshal(S)`` (``encoding/json``), then the same guard on ``E2``;
* ``return string(J) == "true", nil``: the boolean the SDK answered (a multivariate
  flag's variant, a string, marshals quoted and answers ``false``).

And no repository method named ``IsFeatureEnabled`` takes one parameter: nothing of the
repository's can be the ``posthog.Client`` the field holds (test code counts only for a
test caller); no ``go.mod`` of the checkout ``replace``s the SDK, and its import does not
resolve to a package of the checkout.

**An in-memory store keyed by a composite key.** A ``type T sync.Map`` whose boolean
entries are stored under ``<prefix> + "<sep>" + string(flag)``::

    func (m *T) load(flag Flag, distinctID string) (bool, bool) {
        val, ok := (*sync.Map)(m).Load(distinctID + ":" + string(flag))
        if !ok {
            val, ok = (*sync.Map)(m).Load(AnyID + ":" + string(flag))
        }
        if !ok {
            return false, false
        }
        enabled, ok := val.(bool)
        return enabled, ok
    }

    func (m *T) IsFlagEnabled(ctx context.Context, flag Flag, distinctID string, _ map[string]string) (bool, error) {
        enabled, _ := m.load(flag, distinctID)
        return enabled, nil
    }

The accessor binds the first result of one method of its own receiver type, handed the
key and basic-typed parameters, and returns it with ``nil``; that method is the shape
above: ``Load`` calls of the receiver converted to ``*sync.Map``, each keyed by a
composite (a basic-typed parameter or a package constant, a string literal separator,
the key last), the same separator in every one; an optional ``if !ok { return false,
<literal> }``; the value asserted ``.(bool)`` and returned first.

The store, whole: no type other than the store's own is declared as ``sync.Map`` (an alias
or a defined type, anywhere in the checkout); nothing outside the store's package converts a
value to ``sync.Map``; no file that imports the store's package, names its type or names
``sync.Map`` imports ``unsafe`` or calls ``reflect``'s ``Convert``/``NewAt``; and inside the
package every ``sync.Map`` is ``(*sync.Map)(x)`` as the operand of ``Load``, ``Store`` or
``Delete``. A ``Store`` keyed by the composite (a parameter of the key's type in the flag
position, directly or through a local bound once) is a write of a flag whatever its value; any
other ``Store`` must hold a value that is never a ``bool`` (``[]byte``, a string type) under a
key starting with a string literal of its own (``"payload:" + …``). No ``//go:linkname``
reaches the package. For the flag being removed,
production code does not pin it: no non-test declaration that spells the key (a string
of it, or a constant holding it) names a writer, that is a function or method of the
store's package that stores under the composite or a value that may be a ``bool``, or one of that package
naming a writer (the flag registry's writers are judged the same way), and no production
call of a writer is handed a key held in code one step away (a package ``var``, a function
returning one: :func:`flag_cleanup.go_registry.code_held`). A writer handed the flag at run
time (rows of a file) is the store's ordinary use.
"""

from __future__ import annotations

import re
from pathlib import Path

from tree_sitter import Node

from flag_cleanup import cross_file_keys
from flag_cleanup.go_scope import _GO_BASIC_TYPES, _specs, _text, import_specs, local_binding

POSTHOG_PATH = "github.com/posthog/posthog-go"
_PAYLOAD_FIELDS = frozenset({"Key", "DistinctId", "Groups"})
_SLOG_CONTEXT = frozenset({"DebugContext", "InfoContext", "WarnContext", "ErrorContext"})
_STORE_METHODS = frozenset({"Load", "Store", "Delete"})
_CONVERSION = re.compile(r"\bsync\s*\.\s*Map\s*\)?\s*\(")


def accepts(profile, declaration, parameter: str, flag_key: str | None, tests: bool) -> tuple[bool | str, bool]:
    """``(verdict, per_flag)``: ``False`` when ``declaration`` is neither shape (the ordinary
    key proof judges it), ``True`` when it is one that reads its key ``parameter``, or why
    it may not answer ``flag_key``; ``per_flag`` when the verdict depended on the flag."""
    node = declaration.node
    body = declaration.body
    if node.type != "method_declaration" or body is None or body.type != "block":
        return False, False
    memo = profile.__dict__.setdefault("_go_stores_memo", {})
    key = (declaration.where, parameter, tests)
    if key not in memo:
        memo[key] = _shape(profile, declaration, parameter, tests)
    shape = memo[key]
    if shape is None:
        return False, False
    if shape == "posthog":
        return True, False
    if flag_key is None:
        return "reads an in-memory flag store, which is judged for one flag's key only", True
    owner, directory, clause, separator, key_type = shape
    methods = _setters(profile, directory, clause, owner, separator, key_type)
    pinned = _pinned(profile, owner, directory, clause, flag_key, methods)
    if pinned is None:
        from flag_cleanup import go_setters

        # Its setters are the flag's test setters now (:mod:`flag_cleanup.go_setters`), and
        # any other call of one of its methods naming the key an undecided pin.
        go_setters.register_store(directory, clause, owner, methods)
    return (True if pinned is None else pinned), True


def _shape(profile, declaration, parameter: str, tests: bool):
    """``"posthog"``, the in-memory store's ``(type, directory, clause, separator, key
    type)``, or None."""
    if _posthog(profile, declaration, parameter, tests):
        return "posthog"
    return _memory(profile, declaration, parameter)


# -- shared -------------------------------------------------------------------------


def _statements(block: Node) -> list[Node]:
    items = [c for c in block.named_children if c.type != "comment"]
    inner = next((c for c in items if c.type == "statement_list"), None)
    if inner is not None:
        items = [c for c in inner.named_children if c.type != "comment"]
    return items


def _receiver(node: Node) -> tuple[str, str] | None:
    """``(receiver name, its type name)`` of ``func (r *T)`` or ``func (r T)``."""
    receiver = node.child_by_field_name("receiver")
    items = [p for p in receiver.named_children if p.type == "parameter_declaration"] if receiver is not None else []
    if len(items) != 1:
        return None
    names = items[0].children_by_field_name("name")
    written = items[0].child_by_field_name("type")
    if len(names) != 1 or written is None:
        return None
    if written.type == "pointer_type" and len(written.named_children) == 1:
        written = written.named_children[0]
    if written.type != "type_identifier":
        return None
    return _text(names[0]), _text(written)


def _parameter_types(node: Node) -> dict[str, str]:
    """Parameter name -> its written type, whitespace removed."""
    found: dict[str, str] = {}
    parameters = node.child_by_field_name("parameters")
    for item in parameters.named_children if parameters is not None else ():
        if item.type != "parameter_declaration":
            continue
        written = item.child_by_field_name("type")
        for name in item.children_by_field_name("name"):
            found[_text(name)] = re.sub(r"\s+", "", _text(written)) if written is not None else ""
    return found


def _is_parameter(node: Node, name: str, owner: Node) -> bool:
    """Whether identifier ``node`` is the parameter ``name`` of the function ``owner``."""
    if node.type != "identifier" or _text(node) != name:
        return False
    bound = local_binding(node, name)
    if bound is None or bound.type is None or bound.value is not None:
        return False
    holder = bound.type.parent
    while holder is not None and holder.type != "parameter_list":
        holder = holder.parent
    return holder is not None and holder.parent is not None and holder.parent.id == owner.id


def _basic_parameter(node: Node, owner: Node) -> bool:
    if node.type != "identifier":
        return False
    kind = _parameter_types(owner).get(_text(node))
    return kind is not None and kind in _GO_BASIC_TYPES and _is_parameter(node, _text(node), owner)


def _import_name(root: Node, path: str, default: str) -> str | None:
    """The name ``path`` is imported under in a file, or None."""
    for spec in import_specs(root):
        written = spec.child_by_field_name("path")
        if written is None or _text(written).strip('"`') != path:
            continue
        alias = spec.child_by_field_name("name")
        if alias is None:
            return default
        return None if _text(alias) in ("_", ".") else _text(alias)
    return None


def _root(node: Node) -> Node:
    while node.parent is not None:
        node = node.parent
    return node


def _qualified(node: Node | None, path: str, default: str, name: str) -> bool:
    """Whether a written type (or a selector) is ``<import of path>.name``."""
    if node is None:
        return False
    if node.type == "qualified_type":
        package, type_name = node.child_by_field_name("package"), node.child_by_field_name("name")
    elif node.type == "selector_expression":
        package, type_name = node.child_by_field_name("operand"), node.child_by_field_name("field")
        if package is not None and (package.type != "identifier" or local_binding(package, _text(package)) is not None):
            return False
    else:
        return False
    if package is None or type_name is None or _text(type_name) != name:
        return False
    return _text(package) == _import_name(_root(node), path, default)


def _call(node: Node | None, path: str, default: str, function: str) -> list[Node] | None:
    """The arguments of ``<import of path>.function(…)``, or None."""
    if node is None or node.type != "call_expression":
        return None
    callee = node.child_by_field_name("function")
    if not _qualified(callee, path, default, function):
        return None
    arguments = node.child_by_field_name("arguments")
    return [c for c in arguments.named_children if c.type != "comment"] if arguments is not None else []


def _builtin(profile, file, node: Node, name: str) -> bool:
    """Whether identifier ``node`` is the predeclared ``name`` (no local or package binding)."""
    return (
        node.type == "identifier"
        and _text(node) == name
        and local_binding(node, name) is None
        and (file.clause is None or not profile.packages.declares(file.directory, file.clause, name))
    )


def _converted(profile, file, node: Node | None, owner: Node, key: str) -> bool:
    """``string(key)``, or ``key`` itself when it is declared ``string``."""
    if node is None:
        return False
    if node.type == "identifier":
        return _is_parameter(node, key, owner) and _parameter_types(owner).get(key) == "string"
    if node.type != "call_expression":
        return False
    function = node.child_by_field_name("function")
    arguments = node.child_by_field_name("arguments")
    items = [c for c in arguments.named_children if c.type != "comment"] if arguments is not None else []
    return (
        function is not None
        and _builtin(profile, file, function, "string")
        and len(items) == 1
        and _is_parameter(items[0], key, owner)
    )


def _sides(statement: Node) -> tuple[list[Node], list[Node], str] | None:
    """``(left, right, operator)`` of a ``:=`` or ``=`` statement."""
    if statement.type not in ("short_var_declaration", "assignment_statement"):
        return None
    left, right = statement.child_by_field_name("left"), statement.child_by_field_name("right")
    if left is None or right is None:
        return None
    operator = ":=" if statement.type == "short_var_declaration" else _text(statement.child_by_field_name("operator") or right)
    return (
        [c for c in left.named_children if c.type != "comment"],
        [c for c in right.named_children if c.type != "comment"],
        operator,
    )


def _plain_if(statement: Node) -> tuple[Node, list[Node]] | None:
    """``(condition, consequence statements)`` of an ``if`` with no initializer or ``else``."""
    if statement.type != "if_statement":
        return None
    if statement.child_by_field_name("initializer") is not None or statement.child_by_field_name("alternative") is not None:
        return None
    condition, consequence = statement.child_by_field_name("condition"), statement.child_by_field_name("consequence")
    if condition is None or consequence is None:
        return None
    return condition, _statements(consequence)


def _returned(statement: Node) -> list[Node] | None:
    if statement.type != "return_statement":
        return None
    listed = next((c for c in statement.named_children if c.type == "expression_list"), None)
    return [c for c in (listed.named_children if listed is not None else statement.named_children) if c.type != "comment"]


# -- the PostHog payload read --------------------------------------------------------


def _posthog(profile, declaration, key: str, tests: bool) -> bool:
    node = declaration.node
    file = declaration.context[0]
    receiver = _receiver(node)
    if receiver is None or file.clause is None or _import_name(file.root, POSTHOG_PATH, "posthog") is None:
        return False
    owner_name, owner_type = receiver
    from flag_cleanup.go_scope import TypeRef

    owner = TypeRef(file.directory, file.clause, owner_type)
    statements = _statements(declaration.body)
    i = 0
    while i < len(statements) and _kill_switch(profile, declaration, statements[i], owner_name, owner):
        i += 1
    groups = None
    if i < len(statements) and statements[i].type == "var_declaration":
        built = _groups(profile, file, node, statements[i : i + 2] if i + 1 < len(statements) else [])
        if built is None:
            return False
        groups = built
        i += 2
    # The rest is exactly: the read, its guard, the marshal, its guard, the return.
    if len(statements) - i != 5:
        return False
    read, check, marshal, check2, final = statements[i : i + 5]
    return _payload_read(profile, declaration, key, tests, owner_name, owner, groups, read, check, marshal, check2, final)


def _kill_switch(profile, declaration, statement: Node, receiver: str, owner) -> bool:
    """``if R.F { <logging calls>; return false, nil }``, ``F`` a ``bool`` field of ``R``'s struct."""
    parts = _plain_if(statement)
    if parts is None:
        return False
    condition, inner = parts
    if condition.type != "selector_expression":
        return False
    operand, field_node = condition.child_by_field_name("operand"), condition.child_by_field_name("field")
    if operand is None or field_node is None or operand.type != "identifier" or _text(operand) != receiver:
        return False
    written = profile.packages.field_written(owner, _text(field_node))
    if written is None or _text(written[1]) != "bool":
        return False
    if not inner:
        return False
    values = _returned(inner[-1])
    if values is None or [v.type for v in values] != ["false", "nil"]:
        return False
    for item in inner[:-1]:
        if item.type != "expression_statement" or not item.named_children or item.named_children[0].type != "call_expression":
            return False
        call = item.named_children[0]
        if not (profile.log_sink(call, declaration, profile.repo_dir) or _slog_context(profile, declaration, call)):
            return False
    return True


def _slog_context(profile, declaration, call: Node) -> bool:
    """``x.InfoContext(ctx, "literal")`` (and Debug/Warn/Error) on a ``*slog.Logger``, ``ctx`` the
    function's ``context.Context`` parameter, every other argument a literal or basic parameter."""
    function = call.child_by_field_name("function")
    if function is None or function.type != "selector_expression":
        return False
    field_node = function.child_by_field_name("field")
    if field_node is None or _text(field_node) not in _SLOG_CONTEXT:
        return False
    from flag_cleanup.go_scope import _GO_INERT_LITERALS

    arguments = profile.arguments(call)
    if not arguments or not profile._context_parameter(arguments[0], declaration):
        return False
    if not all(a.type in _GO_INERT_LITERALS or _basic_parameter(a, declaration.node) for a in arguments[1:]):
        return False
    # The same receiver check as the logging table's methods: a `*slog.Logger` by written type.
    return profile._typed_method(call, declaration, {("log/slog", "Logger"): _SLOG_CONTEXT})


def _groups(profile, file, owner: Node, statements: list[Node]) -> str | None:
    """The name of the groups local when ``statements`` are ``var G posthog.Groups`` and its
    build (above); None otherwise."""
    if len(statements) != 2:
        return None
    declared, build = statements
    specs = _specs(declared, "var_spec")
    if len(specs) != 1:
        return None
    names = specs[0].children_by_field_name("name")
    if len(names) != 1 or specs[0].child_by_field_name("value") is not None:
        return None
    if not _qualified(specs[0].child_by_field_name("type"), POSTHOG_PATH, "posthog", "Groups"):
        return None
    name = _text(names[0])
    guarded = _plain_if(build)
    source = None
    if guarded is not None:
        condition, inner = guarded
        source = _length_test(profile, file, condition)
        if source is None:
            return None
    else:
        inner = [build]
    if len(inner) != 2:
        return None
    sides = _sides(inner[0])
    if sides is None or sides[2] != "=" or len(sides[0]) != 1 or len(sides[1]) != 1 or _text(sides[0][0]) != name:
        return None
    if _call(sides[1][0], POSTHOG_PATH, "posthog", "NewGroups") != []:
        return None
    loop = inner[1]
    if loop.type != "for_statement":
        return None
    clause = next((c for c in loop.named_children if c.type == "range_clause"), None)
    body = loop.child_by_field_name("body")
    if clause is None or body is None:
        return None
    left, right = clause.child_by_field_name("left"), clause.child_by_field_name("right")
    variables = [c for c in left.named_children if c.type == "identifier"] if left is not None else []
    if right is None or right.type != "identifier" or not variables or (source is not None and _text(right) != source):
        return None
    if not any(_text(c) == ":=" for c in clause.children):
        return None
    kind = _parameter_types(owner).get(_text(right))
    if not _is_parameter(right, _text(right), owner) or not _basic_map(kind):
        return None
    ranged = {_text(v) for v in variables} - {"_"}
    sets = _statements(body)
    if len(sets) != 1 or sets[0].type != "expression_statement" or not sets[0].named_children:
        return None
    call = sets[0].named_children[0]
    function = call.child_by_field_name("function") if call.type == "call_expression" else None
    if function is None or function.type != "selector_expression":
        return None
    operand, field_node = function.child_by_field_name("operand"), function.child_by_field_name("field")
    if operand is None or field_node is None or _text(operand) != name or _text(field_node) != "Set":
        return None
    arguments = profile.arguments(call)
    if len(arguments) != 2 or not all(
        (a.type == "identifier" and _text(a) in ranged and local_binding(a, _text(a)) is not None and local_binding(a, _text(a)).type is None)
        or _basic_parameter(a, owner)
        for a in arguments
    ):
        return None
    return name


def _length_test(profile, file, condition: Node) -> str | None:
    """``P`` of ``len(P) > 0``."""
    if condition.type != "binary_expression" or len(condition.named_children) != 2:
        return None
    if not any(_text(c) == ">" for c in condition.children):
        return None
    left, right = condition.named_children
    if right.type != "int_literal" or _text(right) != "0" or left.type != "call_expression":
        return None
    function = left.child_by_field_name("function")
    arguments = left.child_by_field_name("arguments")
    items = [c for c in arguments.named_children if c.type != "comment"] if arguments is not None else []
    if function is None or not _builtin(profile, file, function, "len") or len(items) != 1 or items[0].type != "identifier":
        return None
    return _text(items[0])


def _basic_map(kind: str | None) -> bool:
    match = re.fullmatch(r"map\[(\w+)\](\w+)", kind or "")
    return match is not None and match.group(1) in _GO_BASIC_TYPES and match.group(2) in _GO_BASIC_TYPES


def _payload_read(profile, declaration, key, tests, receiver, owner, groups, read, check, marshal, check2, final) -> bool:
    node = declaration.node
    file = declaration.context[0]
    sides = _sides(read)
    if sides is None or sides[2] != ":=" or len(sides[0]) != 2 or len(sides[1]) != 1:
        return False
    state, error = (_text(n) for n in sides[0])
    if "_" in (state, error):
        return False
    call = sides[1][0]
    function = call.child_by_field_name("function") if call.type == "call_expression" else None
    if function is None or function.type != "selector_expression":
        return False
    method, holder = function.child_by_field_name("field"), function.child_by_field_name("operand")
    if method is None or _text(method) != "IsFeatureEnabled" or holder is None or holder.type != "selector_expression":
        return False
    base, field_node = holder.child_by_field_name("operand"), holder.child_by_field_name("field")
    if base is None or field_node is None or base.type != "identifier" or _text(base) != receiver:
        return False
    written = profile.packages.field_written(owner, _text(field_node))
    if written is None or not _qualified(written[1], POSTHOG_PATH, "posthog", "Client"):
        return False
    arguments = profile.arguments(call)
    if len(arguments) != 1 or not _payload(profile, file, node, key, groups, arguments[0]):
        return False
    if not _error_guard(profile, file, check, error):
        return False
    sides = _sides(marshal)
    if sides is None or len(sides[0]) != 2 or len(sides[1]) != 1:
        return False
    marshalled, error2 = (_text(n) for n in sides[0])
    if "_" in (marshalled, error2) or marshalled in (state, error):
        return False
    if sides[2] == "=" and error2 != error:
        return False
    if sides[2] not in (":=", "="):
        return False
    argued = _call(sides[1][0], "encoding/json", "json", "Marshal")
    if argued is None or len(argued) != 1 or argued[0].type != "identifier" or _text(argued[0]) != state:
        return False
    if not _error_guard(profile, file, check2, error2):
        return False
    values = _returned(final)
    if values is None or len(values) != 2 or values[1].type != "nil":
        return False
    compared = values[0]
    if compared.type != "binary_expression" or len(compared.named_children) != 2 or not any(_text(c) == "==" for c in compared.children):
        return False
    sides_of = compared.named_children
    literal = next((s for s in sides_of if s.type == "interpreted_string_literal"), None)
    other = next((s for s in sides_of if s != literal), None)
    if literal is None or _text(literal) != '"true"' or other is None or other.type != "call_expression":
        return False
    convert = other.child_by_field_name("function")
    items = profile.arguments(other)
    if convert is None or not _builtin(profile, file, convert, "string") or len(items) != 1 or items[0].type != "identifier" or _text(items[0]) != marshalled:
        return False
    # Test code counts whatever caller is judged: a test may hand production a fake client.
    return not _repository_client(profile, True) and not _sdk_replaced(profile, file)


def _payload(profile, file, owner: Node, key: str, groups: str | None, literal: Node) -> bool:
    """``posthog.FeatureFlagPayload{Key: string(key), DistinctId: <basic parameter>, Groups: G}``."""
    if literal.type != "composite_literal" or not _qualified(literal.child_by_field_name("type"), POSTHOG_PATH, "posthog", "FeatureFlagPayload"):
        return False
    body = literal.child_by_field_name("body")
    seen: set[str] = set()
    for element in body.named_children if body is not None else ():
        if element.type == "comment":
            continue
        if element.type != "keyed_element" or len(element.named_children) != 2:
            return False
        name_node, value = element.named_children
        name_node = name_node.named_children[0] if name_node.type == "literal_element" and name_node.named_children else name_node
        value = value.named_children[0] if value.type == "literal_element" and value.named_children else value
        field_name = _text(name_node)
        if field_name not in _PAYLOAD_FIELDS or field_name in seen:
            return False
        seen.add(field_name)
        if field_name == "Key" and not _converted(profile, file, value, owner, key):
            return False
        if field_name == "DistinctId" and not _basic_parameter(value, owner):
            return False
        if field_name == "Groups" and not (groups is not None and value.type == "identifier" and _text(value) == groups):
            return False
    if "Key" not in seen:
        return False
    if groups is not None:
        # The groups local is read only as this payload's `Groups` (and built by its own `Set`s).
        mentions = [n for n in cross_file_keys.walk(owner.child_by_field_name("body")) if n.type == "identifier" and _text(n) == groups]
        if len(mentions) != 4:  # the `var`, the `=`, the `Set` receiver, the payload field
            return False
    return True


def _error_guard(profile, file, statement: Node, error: str) -> bool:
    """``if E != nil { return <bool literal>, <E | nil | fmt.Errorf("…", E)> }``."""
    parts = _plain_if(statement)
    if parts is None:
        return False
    condition, inner = parts
    if (
        condition.type != "binary_expression"
        or len(condition.named_children) != 2
        or _text(condition.named_children[0]) != error
        or condition.named_children[1].type != "nil"
        or not any(_text(c) == "!=" for c in condition.children)
    ):
        return False
    if len(inner) != 1:
        return False
    values = _returned(inner[0])
    if values is None or len(values) != 2 or values[0].type != "false":
        return False  # the SDK's failure answers off (ruling: `return false, fmt.Errorf(…)`)
    wrapped = values[1]
    if wrapped.type == "nil" or (wrapped.type == "identifier" and _text(wrapped) == error):
        return True
    arguments = _call(wrapped, "fmt", "fmt", "Errorf")
    if arguments is None or len(arguments) < 2 or arguments[0].type not in ("interpreted_string_literal", "raw_string_literal"):
        return False
    return all(a.type == "identifier" and _text(a) == error for a in arguments[1:])


def _sdk_replaced(profile, file) -> bool:
    """Whether the PostHog package built here may be no release of PostHog's: a ``replace``
    of it in a ``go.mod`` of the checkout, or the import resolving into the checkout."""
    from flag_cleanup.openfeature_use import _go_replaced

    name = _import_name(file.root, POSTHOG_PATH, "posthog")
    return _go_replaced(profile.repo_dir, POSTHOG_PATH) or (name is not None and profile.packages.imported(file, name) is not None)


def _repository_client(profile, tests: bool) -> bool:
    """Whether a repository method named ``IsFeatureEnabled`` takes one parameter: a type of
    the repository's that may be the ``posthog.Client`` the read runs on."""
    declarations, unparsed = profile.declarations(profile.repo_dir, "IsFeatureEnabled")
    if unparsed is not None:
        return True
    for candidate in declarations:
        if candidate.top_level or len(candidate.parameters) != 1:
            continue
        if tests or not profile.test_only(candidate, profile.repo_dir):
            return True
    return False


# -- the in-memory composite-key store ----------------------------------------------


def _memory(profile, declaration, key: str) -> tuple[str, Path, str, str, str] | None:
    """``(the store's type name, its package directory and clause, the key separator, the
    key's written type)`` when the accessor reads it (the module docstring), else None."""
    node = declaration.node
    file = declaration.context[0]
    receiver = _receiver(node)
    if receiver is None or file.clause is None:
        return None
    name, owner = receiver
    statements = _statements(declaration.body)
    if len(statements) != 2:
        return None
    sides = _sides(statements[0])
    if sides is None or sides[2] != ":=" or len(sides[0]) != 2 or len(sides[1]) != 1 or _text(sides[0][1]) != "_":
        return None
    value = _text(sides[0][0])
    values = _returned(statements[1])
    if values is None or len(values) != 2 or values[0].type != "identifier" or _text(values[0]) != value or values[1].type != "nil":
        return None
    call = sides[1][0]
    function = call.child_by_field_name("function") if call.type == "call_expression" else None
    if function is None or function.type != "selector_expression":
        return None
    operand, helper = function.child_by_field_name("operand"), function.child_by_field_name("field")
    if operand is None or helper is None or operand.type != "identifier" or _text(operand) != name or local_binding(operand, name) is None:
        return None
    arguments = profile.arguments(call)
    positions = [i for i, a in enumerate(arguments) if _is_parameter(a, key, node)]
    if len(positions) != 1 or not all(i in positions or _basic_parameter(a, node) for i, a in enumerate(arguments)):
        return None
    candidates, unparsed = profile.declarations(profile.repo_dir, _text(helper))
    if unparsed is not None:
        return None
    own = [
        c for c in candidates
        if not c.top_level
        and c.context[0].directory.resolve() == file.directory.resolve()
        and c.context[0].clause == file.clause
        and (_receiver(c.node) or ("", ""))[1] == owner
    ]
    if len(own) != 1 or own[0].body is None or len(own[0].parameters) != len(arguments):
        return None
    loader = own[0]
    loaded_key = loader.parameters[positions[0]]
    if not loaded_key or _parameter_types(loader.node).get(loaded_key) != _parameter_types(node).get(key):
        return None
    if not all(
        i == positions[0] or (p is not None and _parameter_types(loader.node).get(p) in _GO_BASIC_TYPES)
        for i, p in enumerate(loader.parameters)
    ):
        return None
    separator = _loader(profile, loader, loaded_key)
    if separator is None:
        return None
    if not _store_written_in_shape(profile, loader, owner, separator, _parameter_types(node).get(key) or ""):
        return None
    return owner, file.directory, file.clause, separator, _parameter_types(node).get(key) or ""


def _store_operand(profile, file, node: Node | None, receiver: str | None) -> bool:
    """``(*sync.Map)(r)``, ``r`` the method's receiver when ``receiver`` is given."""
    if node is None or node.type != "call_expression":
        return False
    function = node.child_by_field_name("function")
    while function is not None and function.type == "parenthesized_expression" and function.named_children:
        function = function.named_children[0]
    if function is None or function.type != "unary_expression" or _text(function.child_by_field_name("operator") or function) != "*":
        return False
    target = function.child_by_field_name("operand")
    if target is None or target.type != "selector_expression" or _text(target) != "sync.Map":
        return False
    if _import_name(file.root, "sync", "sync") != "sync":
        return False
    items = profile.arguments(node)
    return len(items) == 1 and (receiver is None or (items[0].type == "identifier" and _text(items[0]) == receiver))


def _store_call(profile, file, node: Node | None, receiver: str, method: str) -> list[Node] | None:
    """The arguments of ``(*sync.Map)(receiver).method(…)``."""
    if node is None or node.type != "call_expression":
        return None
    function = node.child_by_field_name("function")
    if function is None or function.type != "selector_expression":
        return None
    field_node = function.child_by_field_name("field")
    if field_node is None or _text(field_node) != method or not _store_operand(profile, file, function.child_by_field_name("operand"), receiver):
        return None
    return profile.arguments(node)


def _composite(profile, file, node: Node | None, owner: Node, key: str, key_type: str | None = None) -> str | None:
    """The separator of ``<prefix> + "<sep>" + string(key)``: the prefix a basic-typed
    parameter or a package constant, the separator a string literal. With ``key_type``,
    ``key`` may be any parameter of that type (a writer's flag)."""
    if node is None or node.type != "binary_expression" or len(node.named_children) != 2 or not any(_text(c) == "+" for c in node.children):
        return None
    front, last = node.named_children
    if front.type != "binary_expression" or len(front.named_children) != 2 or not any(_text(c) == "+" for c in front.children):
        return None
    prefix, separator = front.named_children
    if separator.type != "interpreted_string_literal" or "\\" in _text(separator):
        return None
    if not (_basic_parameter(prefix, owner) and _parameter_types(owner).get(_text(prefix)) == "string") and not _string_constant(profile, file, prefix):
        return None
    if key_type is not None:
        argument = _conversion_argument(profile, file, last)
        if argument is None or argument.type != "identifier" or _parameter_types(owner).get(_text(argument)) != key_type:
            return None
        if not _is_parameter(argument, _text(argument), owner):
            return None
    elif not _converted(profile, file, last, owner, key):
        return None
    return _text(separator)


def _conversion_argument(profile, file, node: Node) -> Node | None:
    if node.type != "call_expression":
        return None
    function = node.child_by_field_name("function")
    items = profile.arguments(node)
    if function is None or not _builtin(profile, file, function, "string") or len(items) != 1:
        return None
    return items[0]


def _string_constant(profile, file, node: Node) -> bool:
    """A package-level constant of the file's package that is one string literal."""
    from flag_cleanup.go_registry import _package_constants

    if node.type != "identifier" or local_binding(node, _text(node)) is not None:
        return False
    return _package_constants(profile, file.directory, file.clause).get(_text(node)) is not None


def _loader(profile, loader, key: str) -> str | None:
    """The separator of every ``Load`` when ``loader`` is the load shape (module docstring)."""
    node = loader.node
    file = loader.context[0]
    receiver = _receiver(node)
    if receiver is None:
        return None
    name = receiver[0]
    statements = _statements(loader.body)
    if len(statements) < 3:
        return None
    sides = _sides(statements[0])
    if sides is None or sides[2] != ":=" or len(sides[0]) != 2 or len(sides[1]) != 1:
        return None
    value, ok = (_text(n) for n in sides[0])
    arguments = _store_call(profile, file, sides[1][0], name, "Load")
    if arguments is None or len(arguments) != 1:
        return None
    separators = {_composite(profile, file, arguments[0], node, key)}
    i = 1
    while i < len(statements):
        parts = _plain_if(statements[i])
        if parts is None or _text(parts[0]) != f"!{ok}" or len(parts[1]) != 1:
            break
        inner = _sides(parts[1][0])
        if inner is None or inner[2] != "=" or [_text(n) for n in inner[0]] != [value, ok] or len(inner[1]) != 1:
            break
        arguments = _store_call(profile, file, inner[1][0], name, "Load")
        if arguments is None or len(arguments) != 1:
            return None
        separators.add(_composite(profile, file, arguments[0], node, key))
        i += 1
    if None in separators or len(separators) != 1:
        return None
    parts = _plain_if(statements[i]) if i < len(statements) else None
    if parts is not None:
        values = _returned(parts[1][0]) if len(parts[1]) == 1 else None
        if _text(parts[0]) != f"!{ok}" or values is None or len(values) != 2 or values[0].type != "false" or values[1].type not in ("true", "false"):
            return None
        i += 1
    if len(statements) - i != 2:
        return None
    sides = _sides(statements[i])
    if sides is None or len(sides[0]) not in (1, 2) or len(sides[1]) != 1 or sides[2] not in (":=", "="):
        return None
    asserted = sides[1][0]
    if asserted.type != "type_assertion_expression":
        return None
    operand, kind = asserted.child_by_field_name("operand"), asserted.child_by_field_name("type")
    if operand is None or kind is None or _text(operand) != value or _text(kind) != "bool":
        return None
    enabled = _text(sides[0][0])
    if enabled == "_":
        return None
    values = _returned(statements[i + 1])
    if not values or values[0].type != "identifier" or _text(values[0]) != enabled:
        return None
    if any(v.type not in ("identifier", "true", "false") for v in values[1:]):
        return None
    # No other write of the names the body binds (the statements above are all of it).
    return next(iter(separators))


def _store_written_in_shape(profile, loader, owner: str, separator: str, key_type: str) -> bool:
    """Every access to the store, across the checkout, is the module docstring's."""
    from flag_cleanup import source_index, syntax
    from flag_cleanup.go_registry import _linknamed

    file = loader.context[0]
    package = profile.packages.package(file.directory, file.clause)
    if not _sync_map_type(package, owner):
        return False
    directory = file.directory.resolve()
    store_path = file.module.import_path(file.directory) if file.module is not None else None
    word = re.compile(rf"\b{re.escape(owner)}\b")
    for source in source_index.files(profile.repo_dir, (".go",), with_ignored=True):
        try:
            text = Path(source.path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return False
        if "sync" not in text and "unsafe" not in text and "reflect" not in text:
            continue
        root = syntax._parse(text, "go")
        clause = next((_text(c.named_children[0]) for c in root.named_children if c.type == "package_clause" and c.named_children), None)
        here = Path(source.path).resolve().parent == directory and clause == file.clause
        imports = _import_paths(root)
        names, dotted = _sync_bindings(root)
        if _sync_map_types(root, names, dotted, owner if here else None):
            return False  # another type that IS sync.Map converts to and from the store
        reflects = "reflect" in imports and re.search(r"\.\s*(?:Convert|NewAt)\s*\(", text) is not None
        if here:
            if "unsafe" in imports or reflects or dotted or names - {"sync"}:
                return False
            continue
        if _conversions(root, names, dotted):
            return False  # a conversion to sync.Map outside the package, whose operand this does not type
        touches = (
            store_path is None or store_path in imports or word.search(text) is not None or _mentions_sync_map(text, names, dotted)
        )
        if touches and ("unsafe" in imports or reflects):
            return False  # the store reached past its type: `unsafe`, or `reflect` converting a value
    if _linknamed(profile, profile.repo_dir, file) is not None:
        return False
    for member in package:
        if member.clause != file.clause:
            return False
        for node in cross_file_keys.walk(member.root):
            if node.type == "selector_expression" and _text(node).replace(" ", "") == "sync.Map":
                if not _store_access(profile, member, node, separator, key_type):
                    return False
    return True


def _import_paths(root: Node) -> set[str]:
    return {
        _text(spec.child_by_field_name("path")).strip('"`')
        for spec in import_specs(root)
        if spec.child_by_field_name("path") is not None
    }


def _sync_bindings(root: Node) -> tuple[set[str], bool]:
    """The names ``sync`` is imported under in a file, and whether it is dot-imported."""
    names: set[str] = set()
    dotted = False
    for spec in import_specs(root):
        path = spec.child_by_field_name("path")
        if path is None or _text(path).strip('"`') != "sync":
            continue
        alias = spec.child_by_field_name("name")
        if alias is None:
            names.add("sync")
        elif _text(alias) == ".":
            dotted = True
        elif _text(alias) != "_":
            names.add(_text(alias))
    return names, dotted


def _is_sync_map(node: Node | None, names: set[str], dotted: bool) -> bool:
    """Whether a written type or an expression is ``sync.Map`` under the file's import of ``sync``."""
    while node is not None and node.type in ("parenthesized_expression", "parenthesized_type") and node.named_children:
        node = node.named_children[0]
    if node is None:
        return False
    if node.type in ("qualified_type", "selector_expression"):
        package = node.child_by_field_name("package") or node.child_by_field_name("operand")
        name = node.child_by_field_name("name") or node.child_by_field_name("field")
        return package is not None and name is not None and _text(name) == "Map" and _text(package) in names and local_binding(package, _text(package)) is None
    return dotted and node.type in ("type_identifier", "identifier") and _text(node) == "Map" and local_binding(node, "Map") is None


def _mentions_sync_map(text: str, names: set[str], dotted: bool) -> bool:
    if dotted and re.search(r"\bMap\b", text):
        return True
    return any(re.search(rf"\b{re.escape(n)}\s*\.\s*Map\b", text) for n in names)


def _sync_map_types(root: Node, names: set[str], dotted: bool, own: str | None) -> bool:
    """Whether a file declares a type that is ``sync.Map`` (an alias or a defined type), other
    than ``own``, the store's own declaration."""
    if not names and not dotted:
        return False
    for node in cross_file_keys.walk(root):
        if node.type not in ("type_spec", "type_alias"):
            continue
        written = node.child_by_field_name("type")
        if not _is_sync_map(written, names, dotted):
            continue
        named = node.child_by_field_name("name")
        if own is not None and node.type == "type_spec" and named is not None and _text(named) == own and node.parent is not None and node.parent.parent is not None and node.parent.parent.type == "source_file":
            continue
        return True
    return False


def _conversions(root: Node, names: set[str] | None = None, dotted: bool = False) -> bool:
    """Whether a file converts anything to ``sync.Map`` or ``*sync.Map`` (under any name the
    file imports ``sync`` as)."""
    names = {"sync"} if names is None else names
    for node in cross_file_keys.walk(root):
        if node.type != "call_expression":
            continue
        function = node.child_by_field_name("function")
        while function is not None and function.type == "parenthesized_expression" and function.named_children:
            function = function.named_children[0]
        if function is not None and function.type == "unary_expression":
            function = function.child_by_field_name("operand")
        if _is_sync_map(function, names, dotted):
            return True
    return False


def _sync_map_type(package, owner: str) -> bool:
    """Whether the package declares ``type owner sync.Map``, once."""
    found = 0
    for member in package:
        for declaration in member.root.named_children:
            if declaration.type != "type_declaration":
                continue
            for spec in declaration.named_children:
                if spec.type not in ("type_spec", "type_alias") or _text(spec.child_by_field_name("name") or spec) != owner:
                    continue
                found += 1
                written = spec.child_by_field_name("type")
                if spec.type != "type_spec" or written is None or _text(written) != "sync.Map" or _import_name(member.root, "sync", "sync") != "sync":
                    return False
    return found == 1


def _store_access(profile, file, mention: Node, separator: str, key_type: str) -> bool:
    """Whether a ``sync.Map`` spelled in the store's package is a type declaration's, or
    the conversion operand of a ``Load``, ``Delete`` or an allowed ``Store``."""
    parent = mention.parent
    if parent is not None and parent.type in ("type_spec",):
        return True
    unary = parent
    if unary is None or unary.type != "unary_expression":
        return False
    group = unary.parent
    conversion = group.parent if group is not None and group.type == "parenthesized_expression" else None
    if conversion is None or conversion.type != "call_expression" or not _store_operand(profile, file, conversion, None):
        return False
    selector = conversion.parent
    if selector is None or selector.type != "selector_expression" or selector.child_by_field_name("operand") != conversion:
        return False
    method = selector.child_by_field_name("field")
    call = selector.parent
    if method is None or _text(method) not in _STORE_METHODS or call is None or call.type != "call_expression":
        return False
    if _text(method) != "Store":
        return True
    arguments = profile.arguments(call)
    if len(arguments) != 2:
        return False
    function = call
    while function is not None and function.type not in ("function_declaration", "method_declaration", "func_literal"):
        function = function.parent
    if function is None or function.type == "func_literal":
        return False
    stored_key, value = arguments
    if _bool_shape(profile, file, stored_key, function, separator, key_type):
        return True  # the flag's own key shape, whatever the value: a writer of the store
    # A value that is never a bool, under a key whose shape is another's (`"payload:" + …`).
    return _never_bool(profile, file, value, function) and _other_shape(profile, file, stored_key, function)


def _bool_shape(profile, file, stored_key: Node, function: Node, separator: str, key_type: str) -> bool:
    """Whether a ``Store``'s key is the boolean entries' shape: ``<prefix> + "<sep>" +
    string(<param of the key's type>)``, directly or through a local bound once."""
    if stored_key.type == "identifier":
        stored_key = _bound_once(stored_key, function)
    return stored_key is not None and _composite(profile, file, stored_key, function, "", key_type) == separator


def _other_shape(profile, file, stored_key: Node, function: Node) -> bool:
    """Whether a ``Store``'s key is a ``+`` chain that starts with a non-empty string literal
    (``"payload:" + id + ":" + string(flag)``): directly, through a local bound once, or as the
    one ``return`` of a function of the package it calls. The boolean entries' shape starts
    with a parameter or a constant, so the two never share a key's construction."""
    if stored_key.type == "identifier":
        stored_key = _bound_once(stored_key, function)
    if stored_key is not None and stored_key.type == "call_expression":
        stored_key = _single_return(profile, file, stored_key)
    while stored_key is not None and stored_key.type == "binary_expression" and stored_key.named_children:
        if not any(_text(c) == "+" for c in stored_key.children):
            return False
        stored_key = stored_key.named_children[0]
    return stored_key is not None and stored_key.type == "interpreted_string_literal" and len(_text(stored_key)) > 2


def _single_return(profile, file, call: Node) -> Node | None:
    """The expression ``f(…)`` returns when ``f`` is the one function of the file's package of
    that name and its body is only ``return <expression>``."""
    function = call.child_by_field_name("function")
    if function is None or function.type != "identifier" or local_binding(function, _text(function)) is not None:
        return None
    found = [
        d
        for member in profile.packages.package(file.directory, file.clause)
        for d in member.root.named_children
        if d.type == "function_declaration" and d.child_by_field_name("name") is not None
        and _text(d.child_by_field_name("name")) == _text(function)
    ]
    if len(found) != 1 or found[0].child_by_field_name("body") is None:
        return None
    statements = _statements(found[0].child_by_field_name("body"))
    values = _returned(statements[0]) if len(statements) == 1 else None
    return values[0] if values is not None and len(values) == 1 else None


def _bound_once(name: Node, function: Node) -> Node | None:
    """The value a local was bound to by its one ``:=``, never written again in ``function``."""
    bound = local_binding(name, _text(name))
    if bound is None or bound.value is None or bound.type is not None:
        return None
    for node in cross_file_keys.walk(function):
        if node.type in ("assignment_statement", "inc_statement", "dec_statement"):
            left = node.child_by_field_name("left") or (node.named_children[0] if node.named_children else None)
            targets = left.named_children if left is not None and left.type == "expression_list" else [left]
            if any(t is not None and t.type == "identifier" and _text(t) == _text(name) for t in targets):
                return None
        if node.type == "unary_expression" and _text(node.child_by_field_name("operator") or node) == "&":
            operand = node.child_by_field_name("operand")
            if operand is not None and _text(operand) == _text(name):
                return None
    return bound.value


def _never_bool(profile, file, value: Node, function: Node, depth: int = 0) -> bool:
    """Whether a stored value can never be a ``bool``: a string or number literal, or a
    parameter declared a slice, an array, a map, a pointer, a channel, a function, or a
    basic or named non-interface type whose underlying type is not ``bool``."""
    if value.type in ("interpreted_string_literal", "raw_string_literal", "int_literal", "float_literal", "rune_literal"):
        return True
    if value.type != "identifier" or not _is_parameter(value, _text(value), function):
        return False
    bound = local_binding(value, _text(value))
    return bound is not None and bound.type is not None and _type_never_bool(profile, file, bound.type, depth)


def _type_never_bool(profile, file, written: Node, depth: int = 0) -> bool:
    if depth > 4:
        return False
    if written.type in ("slice_type", "array_type", "map_type", "pointer_type", "channel_type", "function_type", "struct_type"):
        return True
    if written.type != "type_identifier":
        return False
    name = _text(written)
    if name in _GO_BASIC_TYPES:
        return name != "bool"
    if local_binding(written, name) is not None or file.clause is None:
        return False
    for member in profile.packages.package(file.directory, file.clause):
        for declaration in member.root.named_children:
            if declaration.type != "type_declaration":
                continue
            for spec in declaration.named_children:
                if spec.type == "type_spec" and _text(spec.child_by_field_name("name") or spec) == name:
                    underlying = spec.child_by_field_name("type")
                    return underlying is not None and _type_never_bool(profile, member, underlying, depth + 1)
    return False


# -- the flag being removed ---------------------------------------------------------


def _pinned(profile, owner: str, directory: Path, clause: str, flag_key: str, methods: dict | None = None) -> str | None:
    """A production declaration that spells ``flag_key`` and names a writer of the store
    (:func:`_writers`), as ``path: name``; None when there is none."""
    from flag_cleanup.go_registry import _key_constants, _spells

    memo = profile.__dict__.setdefault("_go_stores_pins", {})
    key = (owner, str(directory), flag_key)
    if key in memo:
        return memo[key]
    writers = _writers(profile, directory, clause)
    found = None
    if writers is None:
        found = "has an in-memory store of flag values whose writers this cannot read"
    elif writers:
        spelled = _key_constants(profile, profile.repo_dir, flag_key)
        named = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in sorted(writers)) + r")\b")
        spelling = [f'"{flag_key}"', f"`{flag_key}`", *spelled]
        for path, text in profile._production_sources(profile.repo_dir):
            if text is None:
                found = f"has an in-memory store of flag values, and {_relative(profile, path)} cannot be read"
                break
            if not named.search(text) or not any(s in text for s in spelling):
                continue
            file = profile.packages.file(Path(path), text)
            if file is None:
                found = f"has an in-memory store of flag values, and {_relative(profile, path)} does not parse"
                break
            for declaration in file.root.named_children:
                if _spells(declaration, flag_key, spelled, file.directory) and _names(declaration, writers):
                    title = declaration.child_by_field_name("name")
                    found = (
                        f"has its in-memory store of flag values set for `{flag_key}` by production code "
                        f"({_relative(profile, path)}: {_text(title) if title is not None else declaration.type})"
                    )
                    break
            if found is not None:
                break
    if found is None and writers:
        from flag_cleanup.go_registry import writer_arguments_held

        # A key one step away from the call (a package `var`, a function returning one)
        # spells nothing in the calling declaration. A setter's key is at its own position.
        positions = {name: shape[0] for name, shape in (methods or {}).items() if shape is not None}
        member_names = frozenset(methods or {})

        def store_value(operand: Node, file) -> bool:
            # A method writer's receiver: the store, or a value this cannot type.
            try:
                found = receiver_type(profile, operand, file)
            except RecursionError:
                return True
            return found is None or (
                found.name == owner and found.directory.resolve() == directory.resolve() and found.clause == clause
            )

        held = writer_arguments_held(
            profile, profile.repo_dir, writers, flag_key, _key_constants(profile, profile.repo_dir, flag_key), positions,
            home=(directory, clause), methods=member_names & writers, receiver_ok=store_value,
        )
        if held is not None:
            found = f"has its in-memory store of flag values written by production code with a key it cannot read ({held})"
    memo[key] = found
    return found


def _relative(profile, path: str) -> str:
    """``path`` spelled from the checkout's root."""
    import os

    from flag_cleanup import source_index

    return os.path.relpath(path, source_index.checkout_root(profile.repo_dir))


def _names(node: Node, names: set[str]) -> bool:
    """Whether ``node`` names one of ``names`` (a call, a method value, a selector)."""
    return any(n.type in ("identifier", "field_identifier") and _text(n) in names for n in cross_file_keys.walk(node))


def _writers(profile, directory: Path, clause: str) -> set[str] | None:
    """The store package's production functions and methods that ``Store`` under the boolean
    entries' key shape, or a value that may be a ``bool``, and those of the package naming one of them, closed over the package (as
    the flag registry's writers are). Closing over the whole checkout by name does not
    work: method names collide across packages and the set runs through the program."""
    bodies: dict[str, list[Node]] = {}
    writers: set[str] = set()
    for member in profile.packages.package(directory, clause):
        if profile.is_test(str(member.path), profile.repo_dir):
            continue
        for declaration in member.root.named_children:
            named = declaration.child_by_field_name("name")
            if declaration.type not in ("function_declaration", "method_declaration") or named is None:
                continue
            bodies.setdefault(_text(named), []).append(declaration)
            for node in cross_file_keys.walk(declaration):
                if node.type != "call_expression":
                    continue
                function = node.child_by_field_name("function")
                field_node = function.child_by_field_name("field") if function is not None and function.type == "selector_expression" else None
                if field_node is None or _text(field_node) != "Store" or not _store_operand(profile, member, function.child_by_field_name("operand"), None):
                    continue
                arguments = profile.arguments(node)
                if len(arguments) == 2 and _never_bool(profile, member, arguments[1], declaration) and _other_shape(
                    profile, member, arguments[0], declaration
                ):
                    continue  # a payload or variant entry, under a key of its own shape
                writers.add(_text(named))
    grown = True
    while grown:
        grown = False
        for name, declarations in bodies.items():
            if name not in writers and any(_names(d, writers) for d in declarations):
                writers.add(name)
                grown = True
    return writers


# -- the store's setters, and the values they are called on ---------------------------


def _setters(profile, directory: Path, clause: str, owner: str, separator: str, key_type: str) -> dict[str, tuple[int, int, int] | None]:
    """Every method of the store type, mapped to its setter shape or None. A setter method is ``func (m *T) M(…, flag <key type>, …, v bool, …)`` whose
    body is only ``(*sync.Map)(m).Store(<prefix> + "<sep>" + string(flag), v)``, the key
    written inline or through ``k := …`` stored once: ``(key index, value index, parameter
    count)``. A name declared twice on the type is dropped."""
    found: dict[str, tuple[int, int, int]] = {}
    seen: set[str] = set()
    for member in profile.packages.package(directory, clause):
        if profile.is_test(str(member.path), profile.repo_dir):
            continue
        for declaration in member.root.named_children:
            if declaration.type != "method_declaration":
                continue
            receiver = _receiver(declaration)
            named = declaration.child_by_field_name("name")
            body = declaration.child_by_field_name("body")
            if receiver is None or receiver[1] != owner or named is None or body is None:
                continue
            name = _text(named)
            if name in seen:
                found.pop(name, None)
                continue
            seen.add(name)
            found[name] = _setter_shape(profile, member, declaration, receiver[0], separator, key_type)
    return found


def _setter_shape(profile, file, declaration: Node, receiver: str, separator: str, key_type: str) -> tuple[int, int, int] | None:
    names: list[str] = []
    parameters = declaration.child_by_field_name("parameters")
    for item in parameters.named_children if parameters is not None else ():
        if item.type != "parameter_declaration":
            return None  # variadic
        slots = item.children_by_field_name("name")
        if not slots:
            return None
        names += [_text(n) for n in slots]
    types = _parameter_types(declaration)
    statements = _statements(declaration.child_by_field_name("body"))
    bound: dict[str, Node] = {}
    if len(statements) == 2:
        sides = _sides(statements[0])
        if sides is None or sides[2] != ":=" or len(sides[0]) != 1 or len(sides[1]) != 1 or sides[0][0].type != "identifier":
            return None
        bound[_text(sides[0][0])] = sides[1][0]
        statements = statements[1:]
    if len(statements) != 1 or statements[0].type != "expression_statement" or not statements[0].named_children:
        return None
    arguments = _store_call(profile, file, statements[0].named_children[0], receiver, "Store")
    if arguments is None or len(arguments) != 2:
        return None
    stored_key, value = arguments
    if stored_key.type == "identifier" and _text(stored_key) in bound:
        stored_key = bound[_text(stored_key)]
    elif bound:
        return None
    if _composite(profile, file, stored_key, declaration, "", key_type) != separator:
        return None
    flag = _conversion_argument(profile, file, stored_key.named_children[1])
    if flag is None or value.type != "identifier" or types.get(_text(value)) != "bool" or not _is_parameter(value, _text(value), declaration):
        return None
    if _text(flag) not in names or _text(value) not in names:
        return None
    return names.index(_text(flag)), names.index(_text(value)), len(names)


def receiver_type(profile, node: Node, file, depth: int = 0):
    """The named type a receiver expression has by Go's static typing: what
    :meth:`go_scope.Packages.static_type` reads, and also a local bound by ``a, b := f()``
    to a result of a repository function (its declared result at that position) or by
    ``x := f()`` (:meth:`go_scope.KeyProfile._call_result_type`), and a field of either."""
    if depth > 8:
        return None
    while node.type == "parenthesized_expression" and node.named_children:
        node = node.named_children[0]
    found = profile.packages.static_type(node, file)
    if found is not None:
        return found
    if node.type == "selector_expression":
        operand, field_node = node.child_by_field_name("operand"), node.child_by_field_name("field")
        if operand is None or field_node is None or field_node.type != "field_identifier":
            return None
        inner = receiver_type(profile, operand, file, depth + 1)
        return None if inner is None else profile.packages.field_type(inner, _text(field_node))
    if node.type != "identifier":
        return None
    name = _text(node)
    bound = local_binding(node, name)
    if bound is None:
        return None
    if bound.type is None and bound.value is not None:
        return profile._call_result_type(bound.value, file)
    from flag_cleanup.go_scope import local_binders

    binders = local_binders(node, name)
    if len(binders) != 1:
        return None
    listed = binders[0].parent
    statement = listed.parent if listed is not None else None
    if listed is None or listed.type != "expression_list" or statement is None or statement.type != "short_var_declaration":
        return None
    left, right = statement.child_by_field_name("left"), statement.child_by_field_name("right")
    if left is None or right is None or left.id != listed.id:
        return None
    values = [c for c in right.named_children if c.type != "comment"]
    if len(values) != 1 or values[0].type != "call_expression":
        return None
    names = [c for c in listed.named_children if c.type != "comment"]
    index = next((i for i, c in enumerate(names) if c.id == binders[0].id), None)
    results = _call_results(profile, values[0], file)
    if index is None or results is None or len(results) != len(names):
        return None
    return results[index]


def _call_results(profile, call: Node, file) -> list | None:
    """The declared result types of the one package-level repository function ``call``
    runs (``f(…)`` of the file's package, ``pkg.F(…)`` of an import of the checkout), one
    per result; None when the call is no such function's or a result is unnamed-typeable."""
    function = call.child_by_field_name("function")
    if function is None:
        return None
    if function.type == "identifier":
        if local_binding(function, _text(function)) is not None or file.clause is None:
            return None
        directory, clause, name = file.directory, file.clause, _text(function)
    elif function.type == "selector_expression":
        operand, field_node = function.child_by_field_name("operand"), function.child_by_field_name("field")
        if operand is None or field_node is None or operand.type != "identifier" or local_binding(operand, _text(operand)) is not None:
            return None
        imported = profile.packages.imported(file, _text(operand))
        if imported is None:
            return None
        directory, clause, name = imported.directory, imported.clause, _text(field_node)
    else:
        return None
    found = []
    for member in profile.packages.package(directory, clause):
        for declaration in member.root.named_children:
            named = declaration.child_by_field_name("name") if declaration.type == "function_declaration" else None
            if named is not None and _text(named) == name:
                found.append((member, declaration))
            elif declaration.type in ("var_declaration", "const_declaration") and re.search(rf"\b{re.escape(name)}\b", _text(declaration)):
                return None  # a package-level value of the name may be what runs
    if len(found) != 1:
        return None
    member, declaration = found[0]
    if declaration.child_by_field_name("type_parameters") is not None:
        return None
    result = declaration.child_by_field_name("result")
    if result is None:
        return None
    if result.type != "parameter_list":
        resolved = profile.packages.resolve_type(result, member)
        return [resolved]
    types = []
    for item in result.named_children:
        if item.type != "parameter_declaration":
            return None
        written = item.child_by_field_name("type")
        count = max(1, len(item.children_by_field_name("name")))
        resolved = profile.packages.resolve_type(written, member) if written is not None else None
        types += [resolved] * count
    return types
