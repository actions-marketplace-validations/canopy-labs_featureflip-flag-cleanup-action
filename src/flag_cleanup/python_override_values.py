"""The values a waffle pin's ``active=`` can take when it is a name.

A test that checks both sides of a flag often loops over its rows, or is
parametrized by them:

.. code-block:: python

    for active, status in ((True, 200), (False, 404)):
        with override_flag("new-checkout", active=active):
            ...

    @pytest.mark.parametrize("active", [True, False])
    def test_page(self, active):
        with override_flag("new-checkout", active=active):
            ...

:func:`values` answers the set of booleans the pin can be handed, or ``None``
when it cannot tell. Only these shapes are read, inside the test that holds
the pin and with nothing between them but blocks:

- a literal, or ``not`` of anything read here;
- a name bound ONLY as a target of one ``for`` around the pin, over a literal
  list or tuple of rows, ``itertools.product`` of literal lists, or a local
  assigned a literal list once and used nowhere else;
- a name bound ONLY as the test's parameter, by one
  ``pytest.mark.parametrize`` (a literal list of rows, ``pytest.param``
  rows, ``ids=`` beside it) or one ``parameterized.expand`` (a literal list,
  or a list comprehension over literal tuples).

Every other use of the name in the test must READ it (an argument, an
operand, a condition): any position that could bind it again (an
assignment, ``with ... as``, a walrus, a nested ``def``) gives ``None``.
That is a whitelist of read positions, so a binding form this module does
not know cannot slip through. A row that is not a literal gives ``None``.

:func:`row_edits` drops the rows of a parametrization that pass the removed
value instead: each row is a test of its own, so the rows left all pin the
kept value and the pin can go.
"""

from __future__ import annotations

from tree_sitter import Node

from flag_cleanup import mock_stubs

_LITERALS = {"true": True, "false": False}
_SEQUENCES = frozenset({"list", "tuple"})
_PATTERNS = frozenset({"pattern_list", "tuple_pattern", "list_pattern"})
_FUNCTIONS = frozenset({"function_definition", "lambda"})
#: Parents under which an identifier is only read, whatever field it is in.
_READ_PARENTS = frozenset(
    {
        "argument_list",
        "tuple",
        "list",
        "set",
        "comparison_operator",
        "boolean_operator",
        "not_operator",
        "binary_operator",
        "unary_operator",
        "conditional_expression",
        "parenthesized_expression",
        "subscript",
        "slice",
        "call",
        "expression_statement",
        "return_statement",
        "assert_statement",
        "if_statement",
        "elif_clause",
        "while_statement",
        "interpolation",
        "list_splat",
        "dictionary_splat",
        "await",
        "expression_list",
    }
)


def _text(node: Node | None) -> str:
    return "" if node is None else node.text.decode("utf-8", "replace")


def _field_is(node: Node, field: str) -> bool:
    parent = node.parent
    child = None if parent is None else parent.child_by_field_name(field)
    return child is not None and child.id == node.id


def _role(node: Node) -> str:
    """``"name"`` for an identifier that is not a variable (a keyword
    argument's name, an attribute's member), ``"read"`` for a variable read,
    ``"other"`` for anything else, a binding among them."""
    parent = node.parent
    if parent is None:
        return "other"
    ancestor = parent
    while ancestor is not None and ancestor.type not in ("block", "module"):
        if ancestor.type in ("as_pattern_target", "pattern_list", "tuple_pattern", "list_pattern"):
            return "other"  # a target, however it is bracketed
        ancestor = ancestor.parent
    if parent.type == "keyword_argument":
        return "name" if _field_is(node, "name") else "read"
    if parent.type == "attribute":
        return "name" if _field_is(node, "attribute") else "read"
    if parent.type == "pair":
        return "read"
    if parent.type in ("assignment", "augmented_assignment"):
        return "read" if _field_is(node, "right") else "other"
    if parent.type in ("for_statement", "for_in_clause"):
        return "read" if _field_is(node, "right") else "other"
    return "read" if parent.type in _READ_PARENTS else "other"


def _uses(scope: Node, name: str) -> list[Node]:
    return [n for n in mock_stubs._walk(scope) if n.type == "identifier" and _text(n) == name]


def _function_of(node: Node) -> Node | None:
    current = node.parent
    while current is not None and current.type not in _FUNCTIONS:
        current = current.parent
    return current


def _inside(node: Node, outer: Node | None) -> bool:
    return outer is not None and outer.start_byte <= node.start_byte and node.end_byte <= outer.end_byte


def _elements(node: Node | None) -> list[Node] | None:
    """A literal list's or tuple's elements; ``None`` for anything else (a
    splat among them included)."""
    while node is not None and node.type == "parenthesized_expression":
        inner = [c for c in node.named_children if c.type != "comment"]
        node = inner[0] if len(inner) == 1 else None
    if node is None or node.type not in _SEQUENCES:
        return None
    children = [c for c in node.named_children if c.type != "comment"]
    return None if any(c.type in ("list_splat", "dictionary_splat") for c in children) else children


def _literal(node: Node | None) -> bool | None:
    while node is not None and node.type == "parenthesized_expression":
        inner = [c for c in node.named_children if c.type != "comment"]
        node = inner[0] if len(inner) == 1 else None
    return None if node is None else _LITERALS.get(node.type)


def _column(rows: list[Node] | None, index: int | None, width: int) -> frozenset[bool] | None:
    """The literal booleans at ``index`` of every row (each row itself when
    ``index`` is ``None``); ``None`` unless every one is a literal."""
    if rows is None:
        return None
    found: set[bool] = set()
    for row in rows:
        if index is None:
            value = _literal(row)
        else:
            cells = _elements(row)
            value = _literal(cells[index]) if cells is not None and len(cells) == width else None
        if value is None:
            return None
        found.add(value)
    return frozenset(found)


def _target(left: Node | None, name: str) -> tuple[int | None, int] | None:
    """Where ``name`` sits in a ``for`` target: ``(None, 1)`` for the bare
    name, ``(i, width)`` for the ``i``-th of a flat tuple of names."""
    if left is None:
        return None
    if left.type == "identifier":
        return (None, 1) if _text(left) == name else None
    if left.type not in _PATTERNS:
        return None
    names = [c for c in left.named_children if c.type != "comment"]
    hits = [i for i, c in enumerate(names) if c.type == "identifier" and _text(c) == name]
    return (hits[0], len(names)) if len(hits) == 1 else None


def _imports_product(root: Node) -> bool:
    for node in root.named_children:
        if node.type != "import_from_statement" or _text(node.child_by_field_name("module_name")) != "itertools":
            continue
        if any(c.type == "dotted_name" and _text(c) == "product" for c in node.children_by_field_name("name")):
            return True
    return False


def _loop_rows(loop: Node, test: Node, root: Node) -> tuple[list[Node] | None, str]:
    """The rows a ``for`` iterates: ``(rows, "rows")`` or, for ``product``,
    ``(arguments, "product")``; ``(None, "")`` when not a literal."""
    right = loop.child_by_field_name("right")
    rows = _elements(right)
    if rows is not None:
        return rows, "rows"
    if right is not None and right.type == "call":
        function = right.child_by_field_name("function")
        arguments = right.child_by_field_name("arguments")
        named = [] if arguments is None else [c for c in arguments.named_children if c.type != "comment"]
        product = (function is not None and function.type == "identifier" and _text(function) == "product" and _imports_product(root)) or (
            _text(function) == "itertools.product"
        )
        if product and named and all(c.type not in ("keyword_argument", "list_splat", "dictionary_splat") for c in named):
            return named, "product"
        return None, ""
    if right is not None and right.type == "identifier":
        # A local assigned a literal once and read only here.
        uses = _uses(test, _text(right))
        if len(uses) != 2 or not any(u.id == right.id for u in uses):
            return None, ""
        other = next(u for u in uses if u.id != right.id)
        assignment = other.parent
        if assignment is None or assignment.type != "assignment" or not _field_is(other, "left"):
            return None, ""
        if assignment.parent is None or assignment.parent.type != "expression_statement" or _function_of(assignment) is None or _function_of(assignment).id != test.id:
            return None, ""
        if assignment.end_byte > loop.start_byte:
            return None, ""
        return _elements(assignment.child_by_field_name("right")), "rows"
    return None, ""


def _from_loop(name: str, binding: Node, call: Node, test: Node, root: Node) -> frozenset[bool] | None:
    loop = binding.parent
    while loop is not None and loop.type in _PATTERNS:
        loop = loop.parent
    if loop is None or loop.type != "for_statement" or _function_of(loop) is None or _function_of(loop).id != test.id:
        return None
    if not _inside(call, loop.child_by_field_name("body")):
        return None
    where = _target(loop.child_by_field_name("left"), name)
    if where is None:
        return None
    rows, kind = _loop_rows(loop, test, root)
    index, width = where
    if kind == "rows":
        return _column(rows, index, width)
    if kind == "product" and rows is not None and index is not None and width == len(rows):
        return _column(_elements(rows[index]), None, 1)
    return None


def _decorator_calls(test: Node) -> list[Node]:
    outer = test.parent
    if outer is None or outer.type != "decorated_definition":
        return []
    calls = []
    for decorator in (c for c in outer.children if c.type == "decorator"):
        inner = [c for c in decorator.named_children if c.type != "comment"]
        calls += [inner[0]] if len(inner) == 1 and inner[0].type == "call" else []
    return calls


def _arguments(call: Node) -> tuple[list[Node], dict[str, Node]]:
    arguments = call.child_by_field_name("arguments")
    children = [] if arguments is None else [c for c in arguments.named_children if c.type != "comment"]
    keywords = {
        _text(c.child_by_field_name("name")): c.child_by_field_name("value")
        for c in children if c.type == "keyword_argument"
    }
    return [c for c in children if c.type != "keyword_argument"], keywords


def _string(node: Node | None) -> str | None:
    if node is None or node.type != "string":
        return None
    parts = [c for c in node.named_children if c.type == "string_content"]
    return _text(parts[0]) if len(parts) == 1 and not _text(node)[:1].lower() in ("f", "b") else None


def _row_cells(row: Node, param_calls: frozenset[str], width: int) -> list[Node] | None:
    if row.type == "call" and "".join(_text(row.child_by_field_name("function")).split()) in param_calls:
        positional, keywords = _arguments(row)
        if set(keywords) - {"id", "marks"}:
            return None
        return positional if len(positional) == width else None
    if width == 1:
        return [row]
    cells = _elements(row)
    return cells if cells is not None and len(cells) == width else None


def _parametrized(name: str, test: Node) -> frozenset[bool] | None:
    """The values parametrize hands parameter ``name`` of ``test``."""
    found: frozenset[bool] | None = None
    for call in _decorator_calls(test):
        callee = "".join(_text(call.child_by_field_name("function")).split())
        positional, keywords = _arguments(call)
        if callee in ("pytest.mark.parametrize", "mark.parametrize"):
            names_node = positional[0] if positional else keywords.get("argnames")
            rows_node = positional[1] if len(positional) > 1 else keywords.get("argvalues")
            if set(keywords) - {"argnames", "argvalues", "ids"} or len(positional) > 2:
                if name in _text(names_node):
                    return None
                continue
            text = _string(names_node)
            if text is not None:
                names = [n.strip() for n in text.split(",") if n.strip()]
            else:
                strings = [_string(c) for c in (_elements(names_node) or [])]
                if not strings or any(s is None for s in strings):
                    if name in _text(names_node):
                        return None
                    continue
                names = [s.strip() for s in strings]
            if name not in names:
                continue
            if found is not None or names.count(name) != 1:
                return None
            index, width = names.index(name), len(names)
            rows = _elements(rows_node)
            if rows is None:
                return None
            column: set[bool] = set()
            for row in rows:
                cells = _row_cells(row, frozenset({"pytest.param", "param"}), width)
                value = _literal(cells[index]) if cells is not None else None
                if value is None:
                    return None
                column.add(value)
            found = frozenset(column)
        elif callee in ("parameterized.expand", "expand"):
            params = _parameters(test)
            if params is None or name not in params:
                return None
            if found is not None or set(keywords) - {"name_func", "doc_func", "skip_on_empty"} or len(positional) != 1:
                return None
            index = params.index(name)
            found = _expanded(positional[0], index)
            if found is None:
                return None
    return found


def _parameters(test: Node) -> list[str] | None:
    """The test's parameter names after ``self``/``cls`` of a method; ``None``
    when one is not a plain name."""
    parameters = test.child_by_field_name("parameters")
    if parameters is None:
        return None
    names = []
    for child in (c for c in parameters.named_children if c.type != "comment"):
        if child.type != "identifier":
            return None
        names.append(_text(child))
    outer = test.parent if test.parent is not None and test.parent.type == "decorated_definition" else test
    block = outer.parent
    method = block is not None and block.type == "block" and block.parent is not None and block.parent.type == "class_definition"
    return names[1:] if method and names else names


def _plain_comprehension(node: Node) -> bool:
    """A comprehension with no ``if`` clause whose every ``for`` iterates a
    literal: cutting one clause's values then cuts whole rows and can never
    leave it empty."""
    clauses = [c for c in node.named_children if c.type in ("for_in_clause", "if_clause")]
    return all(c.type == "for_in_clause" and _elements(c.child_by_field_name("right")) is not None for c in clauses)


def _expanded(rows_node: Node, index: int) -> frozenset[bool] | None:
    rows = _elements(rows_node)
    if rows is not None:
        column: set[bool] = set()
        for row in rows:
            if row.type == "call" and "".join(_text(row.child_by_field_name("function")).split()) in ("param", "parameterized.param"):
                positional, keywords = _arguments(row)
                cells = positional if not keywords else None
            else:
                cells = _elements(row)
                if cells is None:
                    cells = [row] if index == 0 else None
            value = _literal(cells[index]) if cells is not None and index < len(cells) else None
            if value is None:
                return None
            column.add(value)
        return frozenset(column)
    if rows_node.type != "list_comprehension" or not _plain_comprehension(rows_node):
        return None
    body = rows_node.child_by_field_name("body")
    cells = _elements(body)
    if cells is None or index >= len(cells):
        return None
    cell = cells[index]
    value = _literal(cell)
    if value is not None:
        return frozenset({value})
    if cell.type != "identifier":
        return None
    clauses = [c for c in rows_node.named_children if c.type == "for_in_clause"]
    bound = [c for c in clauses if any(n.type == "identifier" and _text(n) == _text(cell) for n in mock_stubs._walk(c.child_by_field_name("left")))]
    if len(bound) != 1 or bound[0].child_by_field_name("left").type != "identifier":
        return None
    return _column(_elements(bound[0].child_by_field_name("right")), None, 1)


def values(expression: Node | None, call: Node, test: Node, root: Node) -> frozenset[bool] | None:
    """The booleans ``expression`` (a pin's ``active=``, in ``call``, inside
    ``test``) can be; ``None`` when this cannot tell (see the module
    docstring)."""
    while expression is not None and expression.type == "parenthesized_expression":
        inner = [c for c in expression.named_children if c.type != "comment"]
        expression = inner[0] if len(inner) == 1 else None
    if expression is None:
        return None
    literal = _LITERALS.get(expression.type)
    if literal is not None:
        return frozenset({literal})
    if expression.type == "not_operator":
        inner = values(expression.child_by_field_name("argument"), call, test, root)
        return None if inner is None else frozenset(not v for v in inner)
    if expression.type != "identifier" or _function_of(call) is None or _function_of(call).id != test.id:
        return None
    name = _text(expression)
    parameters = test.child_by_field_name("parameters")
    bindings = []
    for use in _uses(test, name):
        role = _role(use)
        if role == "other":
            bindings.append(use)
    in_parameters = [b for b in bindings if _inside(b, parameters)]
    if len(bindings) != 1:
        return None
    if in_parameters:
        return _parametrized(name, test)
    return _from_loop(name, bindings[0], call, test, root)


# --- dropping the rows that pin the removed value -------------------------------


def _filter_sequence(sequence: Node, keep: list[bool], data: bytes) -> list[tuple[int, int, bytes]] | None:
    """Edits deleting the elements of literal ``sequence`` whose ``keep`` is
    false; ``None`` when none would be left, or a tuple left with one element
    would need a comma this cannot place."""
    elements = _elements(sequence) if sequence.type in _SEQUENCES else None
    if elements is None or len(elements) != len(keep) or not any(keep):
        return None
    if all(keep):
        return []
    if sequence.type == "tuple" and sum(keep) == 1:
        if b"\n" in data[sequence.start_byte : sequence.end_byte]:
            return None
        kept = next(e for e, k in zip(elements, keep) if k)
        return [(sequence.start_byte, sequence.end_byte, b"(" + data[kept.start_byte : kept.end_byte] + b",)")]
    edits: list[tuple[int, int, bytes]] = []
    i = 0
    while i < len(elements):
        if keep[i]:
            i += 1
            continue
        j = i
        while j < len(elements) and not keep[j]:
            j += 1
        if j < len(elements):
            edits.append((elements[i].start_byte, elements[j].start_byte, b""))
        else:
            edits.append((elements[i - 1].end_byte, elements[j - 1].end_byte, b""))
        i = j
    return edits


def _parametrize_rows(name: str, test: Node, removed: bool, data: bytes) -> list[tuple[int, int, bytes]] | None:
    """Edits dropping the rows of the one parametrization of ``name`` that
    hand it ``removed``; ``None`` when that cannot be done."""
    found: list[tuple[int, int, bytes]] | None = None
    for call in _decorator_calls(test):
        callee = "".join(_text(call.child_by_field_name("function")).split())
        positional, keywords = _arguments(call)
        if callee in ("pytest.mark.parametrize", "mark.parametrize"):
            if keywords or len(positional) != 2:
                if name in _text(call):
                    return None
                continue
            names_node, rows_node = positional
            text = _string(names_node)
            if text is None:
                if name in _text(names_node):
                    return None
                continue
            names = [n.strip() for n in text.split(",") if n.strip()]
            if name not in names:
                continue
            if found is not None:
                return None
            index, width = names.index(name), len(names)
            rows = _elements(rows_node)
            if rows is None:
                return None
            keep = []
            for row in rows:
                cells = _row_cells(row, frozenset({"pytest.param", "param"}), width)
                value = _literal(cells[index]) if cells is not None else None
                if value is None:
                    return None
                keep.append(value is not removed)  # identity: bools
            found = _filter_sequence(rows_node, keep, data)
            if found is None:
                return None
        elif callee in ("parameterized.expand", "expand"):
            params = _parameters(test)
            if params is None or name not in params or found is not None or keywords or len(positional) != 1:
                return None
            rows_node = positional[0]
            index = params.index(name)
            listed = _elements(rows_node)
            if listed is not None:
                keep = []
                for row in listed:
                    cells = _elements(row)
                    value = _literal(cells[index]) if cells is not None and index < len(cells) else None
                    if value is None:
                        return None
                    keep.append(value is not removed)  # identity: bools
                found = _filter_sequence(rows_node, keep, data)
                if found is None:
                    return None
                continue
            if rows_node.type != "list_comprehension" or not _plain_comprehension(rows_node):
                return None
            body = _elements(rows_node.child_by_field_name("body"))
            if body is None or index >= len(body) or body[index].type != "identifier":
                return None
            cell = _text(body[index])
            clauses = [c for c in rows_node.named_children if c.type == "for_in_clause"]
            bound = [c for c in clauses if any(n.type == "identifier" and _text(n) == cell for n in mock_stubs._walk(c.child_by_field_name("left")))]
            if len(bound) != 1 or bound[0].child_by_field_name("left").type != "identifier":
                return None
            sequence = bound[0].child_by_field_name("right")
            literals = [_literal(e) for e in (_elements(sequence) or [])]
            if not literals or any(v is None for v in literals):
                return None
            found = _filter_sequence(sequence, [v is not removed for v in literals], data)  # identity: bools
            if found is None:
                return None
    return found or None


def row_edits(
    expression: Node | None, call: Node, test: Node, root: Node, data: bytes, removed: bool
) -> list[tuple[int, int, bytes]] | None:
    """Edits dropping the parametrized rows that hand the pin ``call``
    ``removed``, when its ``active=`` is the bare name of a test parameter
    filled by one ``pytest.mark.parametrize`` or ``parameterized.expand``:
    each row is its own test, so the rows left all pin the kept value.
    ``None`` when the rows cannot be dropped that way."""
    if expression is None or expression.type != "identifier" or values(expression, call, test, root) is None:
        return None
    name = _text(expression)
    parameters = test.child_by_field_name("parameters")
    if parameters is None or not any(_inside(u, parameters) for u in _uses(test, name)):
        return None
    return _parametrize_rows(name, test, removed, data)
