"""Go: a mock's stub that returns a field of a table-driven test's row.

    for _, tt := range tests {
        t.Run(tt.name, func(t *testing.T) {
            m.EXPECT().IsEnabled(ctx, flags.NewCheckout).Return(tt.newCheckout).Maybe()
            …

Each row says, in its own ``newCheckout`` value, which branch it exercises, as a
literal stub says it for a whole test (:mod:`flag_cleanup.mock_stubs`). Once the
read is folded to the kept value, a row whose value is the REMOVED one describes
behaviour the code can no longer produce, and goes; the rows of the kept value
stay, and the stub, now about a call that never happens, goes. The field then
reads nothing, and :mod:`flag_cleanup.go_table_fields` removes it when it can
prove that.

:func:`find` answers only when every row's value is plain to read and nothing
can change it between the row and the stub:

* the loop ranges over a ``[]struct{…}{…}`` literal (inline, or a local
  declared once and touched nowhere else), the field is declared once as
  ``bool``, and every row is keyed with the field ``true``, ``false`` or absent
  (Go's zero value, ``false``);
* the stub runs once for every row: on the way up from it to the loop there is
  nothing but blocks and the function literal of a ``t.Run(…)`` call made as a
  statement on a name declared ``*testing.T``, ``*testing.B`` or ``testing.TB``
  (no ``if``, ``switch``, inner loop or other closure);
* no statement before the stub on that way (in the loop's body or the subtest's)
  can leave the iteration or end the subtest: no ``return``, ``continue``,
  ``break`` or ``goto``, no ``panic``, ``t.Skip…``, ``t.Fatal…`` or ``FailNow``,
  nor an ``if``/``switch``/``select`` holding one, so every row reaches the stub;
* the loop variable is never assigned, incremented, or has its address taken,
  and the field is never written, anywhere in the loop (a ``tt := tt`` copy in
  the loop's own block is the same value);
* the loop's index, if it names one, is not read (deleting a row shifts it);
* the field feeds no other line of a test double in the loop (another flag's
  stub returning it would lose its rows with this one's);
* the test holds no other stub of the key (two stubs of one call: which answers
  is the mocking library's choice).
* each row sits on lines of its own, so deleting it deletes nothing else.

Anything else is ``None``, and the stub is left unprovable: the fold then
reaches it, and the post-transform checks refuse what that leaves.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from tree_sitter import Node

from flag_cleanup import go_defaults
from flag_cleanup.syntax import _walk


def _text(node: Node) -> str:
    return node.text.decode("utf-8", "replace")


@dataclass(frozen=True)
class TableStub:
    #: The enclosing function's name, for the rows' labels and the field's removal.
    function: str
    field: str
    #: ``(row, value, "Function/title")`` of every row, in order.
    rows: tuple[tuple[Node, bool, str], ...]


def find(statement: Node, variable: str, field: str) -> TableStub | None:
    """The table whose rows decide ``statement``, a stub returning ``variable.field``."""
    loop = _loop_running(statement)
    if loop is None:
        return None
    table = go_defaults._table(loop, variable)
    declared = go_defaults._fields(table) if table is not None else None
    if table is None or declared is None or declared.get(field) != "bool":
        return None
    if not _unchanged(loop, variable, field) or _parallel_without_copy(loop, variable):
        return None
    if _index_read(loop) or _feeds_another_double(loop, statement, variable, field):
        return None
    literal = next((c for c in table.named_children if c.type == "literal_value"), None)
    function = go_defaults._enclosing_function(loop)
    named = function.child_by_field_name("name") if function is not None else None
    if literal is None or named is None:
        return None
    rows: list[tuple[Node, bool, str]] = []
    elements = [c for c in literal.named_children if c.type != "comment"]
    if len(elements) != len(literal.named_children):
        return None  # a comment between rows: whose is it?
    for index, element in enumerate(elements):
        values = go_defaults._row_values(element)
        if values is None or not go_defaults._own_lines(element):
            return None
        value = values.get(field)
        if value is not None and value.type not in ("true", "false"):
            return None
        title = next(
            (t for f in go_defaults._TITLE_FIELDS if f in values and (t := go_defaults._string_value(values[f])) is not None),
            None,
        )
        rows.append((element, value is not None and value.type == "true", f"{_text(named)}/{title if title is not None else f'row {index + 1}'}"))
    return TableStub(_text(named), field, tuple(rows)) if rows else None


def _loop_running(statement: Node) -> Node | None:
    """The ``for … range`` loop ``statement`` runs once per iteration of, when nothing
    between them can skip it."""
    child, node = statement, statement.parent
    while node is not None:
        if node.type in ("block", "statement_list"):
            if any(_may_leave(s) for s in node.named_children if s.end_byte <= child.start_byte):
                return None  # a row may leave before it reaches the stub
            child, node = node, node.parent
            continue
        if node.type == "for_statement":
            return node
        if node.type == "func_literal":
            arguments = node.parent
            call = arguments.parent if arguments is not None else None
            holder = call.parent if call is not None else None
            function = call.child_by_field_name("function") if call is not None and call.type == "call_expression" else None
            field = function.child_by_field_name("field") if function is not None and function.type == "selector_expression" else None
            if (
                arguments is None
                or arguments.type != "argument_list"
                or [c for c in arguments.named_children if c.type != "comment"][-1:] != [node]
                or field is None
                or _text(field) != "Run"
                or not _testing_value(function.child_by_field_name("operand"))
                or holder is None
                or holder.type != "expression_statement"
            ):
                return None
            child, node = holder, holder.parent
            continue
        return None
    return None


#: Jumps that leave a subtest or skip an iteration.
_JUMPS = frozenset({"return_statement", "continue_statement", "break_statement", "goto_statement"})
#: Calls that end a test early, skipped or failed.
_ENDS = frozenset({"Skip", "Skipf", "SkipNow", "Fatal", "Fatalf", "FailNow", "Goexit"})


def _may_leave(statement: Node) -> bool:
    """Whether ``statement`` may end the iteration or the subtest before what follows it
    runs: a jump (a closure's own ``return`` aside), ``panic``, or a call that skips or
    fails the test, anywhere inside it."""
    stack = [statement]
    while stack:
        node = stack.pop()
        if node.type in _JUMPS and not _inside_closure(node, statement):
            return True
        if node.type == "call_expression":
            function = node.child_by_field_name("function")
            name = (
                function.child_by_field_name("field")
                if function is not None and function.type == "selector_expression"
                else function
            )
            if name is not None and _text(name) in _ENDS | {"panic"}:
                return True
        stack.extend(node.named_children)
    return False


def _inside_closure(node: Node, top: Node) -> bool:
    parent = node.parent
    while parent is not None and parent.id != top.id:
        if parent.type == "func_literal":
            return True
        parent = parent.parent
    return False


#: What a subtest's ``Run`` receiver may be declared as: it runs the function, once, now.
_TESTING_TYPES = frozenset({"*testing.T", "*testing.B", "testing.TB"})


def _testing_value(operand: Node | None) -> bool:
    """Whether ``operand`` is a name declared with a ``testing`` type (``t *testing.T``).
    Another ``Run(func…)`` may run its function later, more than once, or not at all."""
    from flag_cleanup.go_scope import local_binding

    if operand is None or operand.type != "identifier":
        return False
    bound = local_binding(operand, _text(operand))
    return bound is not None and bound.type is not None and "".join(_text(bound.type).split()) in _TESTING_TYPES


def _index_read(loop: Node) -> bool:
    """Whether the loop names its index and its body reads it: deleting a row shifts every
    later row's index (``wants[i]``)."""
    clause = next((c for c in loop.named_children if c.type == "range_clause"), None)
    left = clause.child_by_field_name("left") if clause is not None else None
    names = [c for c in left.named_children if c.type == "identifier"] if left is not None and left.type == "expression_list" else []
    if len(names) != 2 or _text(names[0]) == "_":
        return False
    index = _text(names[0])
    body = loop.child_by_field_name("body")
    return body is None or any(n.type == "identifier" and _text(n) == index for n in _walk(body))


def _feeds_another_double(loop: Node, statement: Node, variable: str, field: str) -> bool:
    """Whether ``variable.field`` also feeds another line of a test double in the loop
    (``other.EXPECT()….Return(tt.field)``, ``m.On(…).Return(tt.field)``): a live flag's
    rows would go with this one's."""
    from flag_cleanup import mock_stubs  # it imports this module

    body = loop.child_by_field_name("body")
    if body is None:
        return True
    for node in _walk(body):
        if node.type != "selector_expression" or statement.start_byte <= node.start_byte < statement.end_byte:
            continue
        operand = node.child_by_field_name("operand")
        member = node.child_by_field_name("field")
        if operand is None or member is None or _text(operand) != variable or _text(member) != field:
            continue
        holder = node
        while holder.parent is not None and holder.parent.type not in ("block", "statement_list"):
            holder = holder.parent
        text = _text(holder)
        if mock_stubs._DSL.search(text) or re.search(r"\.\s*(?:Return|On)\s*\(", text):
            return True
    return False


def _unchanged(loop: Node, variable: str, field: str) -> bool:
    """Whether nothing in ``loop`` can change ``variable.field`` before it is read."""
    body = loop.child_by_field_name("body")
    if body is None:
        return False
    for node in _walk(body):
        if node.type == "identifier" and _text(node) == variable:
            parent = node.parent
            if parent is not None and parent.type == "selector_expression" and parent.child_by_field_name("operand") == node:
                target = parent
            elif _plain_copy(node, variable, body):
                continue
            else:
                return False  # handed on whole: a call may change it
            holder = target.parent
            if holder is not None and holder.type == "unary_expression" and _text(holder.child_by_field_name("operator")) == "&":
                return False
            if holder is not None and holder.type == "inc_statement" or holder is not None and holder.type == "dec_statement":
                return False
            if holder is not None and holder.type == "expression_list":
                statement = holder.parent
                if (
                    statement is not None
                    and statement.type in ("assignment_statement", "short_var_declaration")
                    and statement.child_by_field_name("left") == holder
                ):
                    return False
    return True


def _parallel_without_copy(loop: Node, variable: str) -> bool:
    """A ``t.Parallel()`` subtest with no ``tt := tt`` copy: before Go 1.22 every
    iteration shares the loop variable, so a parallel subtest may read a later row's."""
    body = loop.child_by_field_name("body")
    if body is None:
        return True
    parallel = any(
        n.type == "call_expression"
        and (f := n.child_by_field_name("function")) is not None
        and f.type == "selector_expression"
        and (name := f.child_by_field_name("field")) is not None
        and _text(name) == "Parallel"
        for n in _walk(body)
    )
    copied = any(n.type == "identifier" and _text(n) == variable and _plain_copy(n, variable, body) for n in _walk(body))
    return parallel and not copied


def _plain_copy(node: Node, variable: str, body: Node) -> bool:
    """``tt := tt`` directly in the loop's block: either side of it."""
    holder = node.parent
    statement = holder.parent if holder is not None and holder.type == "expression_list" else None
    if statement is None or statement.type != "short_var_declaration" or statement.parent is None:
        return False
    if statement.parent.id != body.id and not (statement.parent.type == "statement_list" and statement.parent.parent is not None and statement.parent.parent.id == body.id):
        return False
    left = statement.child_by_field_name("left")
    right = statement.child_by_field_name("right")
    return (
        left is not None
        and right is not None
        and [_text(c) for c in left.named_children] == [variable]
        and [_text(c) for c in right.named_children] == [variable]
    )
