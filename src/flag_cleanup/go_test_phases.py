"""A Go test that pins a flag store's key to BOTH values: the removed-value phase goes.

``ti.flags.SetFlag(Key, org, true)`` … ``ti.flags.SetFlag(Key, org, false)`` in one test
runs the statements between the two writes with the store answering ``true`` for the key.
When ``true`` is the removed value, those statements test a branch the removal deletes,
and the statements after the second write test the one it keeps. The removed-value phase
(from its write up to the next write of the same entry, or to the end of the test's body
when nothing writes it back) is deleted, and so is the kept-value write, which is dead
setup once no read of the key is left. The rest of the test runs as it did.

Only for a store proven by :mod:`flag_cleanup.go_stores` (whose setters
:mod:`flag_cleanup.go_setters` decides), and only when the kept value is ``false``, what
the store answers for a key no test wrote. Every test that never writes the key reads
that answer: with ``false`` kept, they ran the kept branch before and still do. With
``true`` kept they ran the removed one, which no deletion here could repair, so the
pin is left to refuse the flag as before.

A phase is only cut when the rest of the test cannot tell (each a refusal, leaving the
test whole):

- the removed-value write is a statement of the test function's own body, and so is the
  write that ends the phase, which writes the SAME entry (same receiver and arguments,
  only the value differs);
- the phase holds no ``return``, ``goto``, label, ``defer``, ``go`` or ``break``/``continue``
  of the body, and no function literal (it could be called later);
- no name the phase declares is spelled after it;
- every name the phase assigns is, at its next spelling after the phase, assigned again by
  a plain ``=`` statement of the body whose right side does not spell it, and no function
  literal of the test spells it;
- no local declared before the phase is spelled only inside it (Go rejects an unused one).
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from tree_sitter import Node

from flag_cleanup.syntax import _walk

#: Statements that leave or jump within the body, or run later: a phase holding one is
#: not cut.
_JUMPS = frozenset(
    {"return_statement", "goto_statement", "labeled_statement", "defer_statement", "go_statement",
     "break_statement", "continue_statement", "fallthrough_statement", "func_literal"}
)


def _text(node: Node) -> str:
    return node.text.decode("utf-8")


def _entry(statement: Node) -> str:
    """The setter call with its value argument cut: two writes of one entry agree here."""
    compact = "".join(_text(statement).split())
    return re.sub(r",(?:true|false)\)$", ")", compact)


def _body_list(test: Node) -> Node | None:
    body = test.child_by_field_name("body")
    if body is None:
        return None
    return next((c for c in body.named_children if c.type == "statement_list"), None)


def _identifiers(nodes: Iterable[Node]) -> list[Node]:
    return [n for node in nodes for n in _walk(node) if n.type == "identifier"]


def _declared(statement: Node) -> set[str]:
    """The names a statement of the body declares into it."""
    found: set[str] = set()
    if statement.type in ("short_var_declaration", "var_declaration", "const_declaration"):
        for node in _walk(statement):
            if node.type in ("var_spec", "const_spec"):
                found |= {_text(n) for n in node.children_by_field_name("name")}
        if statement.type == "short_var_declaration":
            left = statement.child_by_field_name("left")
            if left is not None:
                found |= {_text(n) for n in left.named_children if n.type == "identifier"}
    elif statement.type == "type_declaration":
        found |= {_text(n) for n in _walk(statement) if n.type == "type_identifier" and n.parent is not None
                  and n.parent.type in ("type_spec", "type_alias")}
    return found


def _assigned(nodes: Iterable[Node]) -> set[str]:
    """The names an assignment, ``++``/``--`` or ``&x`` in ``nodes`` may change."""
    found: set[str] = set()
    for node in (n for root in nodes for n in _walk(root)):
        if node.type == "assignment_statement":
            left = node.child_by_field_name("left")
            for target in left.named_children if left is not None else []:
                root_name = target
                while root_name.type in ("selector_expression", "index_expression", "parenthesized_expression"):
                    inner = root_name.child_by_field_name("operand") or (root_name.named_children or [None])[0]
                    if inner is None:
                        break
                    root_name = inner
                if root_name.type == "identifier":
                    found.add(_text(root_name))
        elif node.type in ("inc_statement", "dec_statement"):
            found |= {_text(n) for n in node.named_children if n.type == "identifier"}
        elif node.type == "unary_expression" and _text(node).startswith("&"):
            found |= {_text(n) for n in node.named_children if n.type == "identifier"}
    return found


def _reassigned_first(name: str, after: list[Node]) -> bool:
    """Whether the first statement after the phase that spells ``name`` assigns it
    afresh with a plain ``=``, before anything reads it."""
    for statement in after:
        if not any(_text(n) == name for n in _identifiers([statement])):
            continue
        if statement.type != "assignment_statement":
            return False
        operator = next((c for c in statement.children if not c.is_named), None)
        left, right = statement.child_by_field_name("left"), statement.child_by_field_name("right")
        if operator is None or _text(operator) != "=" or left is None or right is None:
            return False
        targets = [_text(n) for n in left.named_children]
        return name in targets and not any(_text(n) == name for n in _identifiers([right]))
    return True


def phases(
    test: Node,
    name: str | None,
    stubs: list[tuple[Node, bool]],
    treatment: bool,
    doubles: list[Node],
    decided: Mapping[tuple[int, int], bool],
    store_names: frozenset[str],
    checkout: tuple[str, str] | None = None,
) -> list[tuple[int, int, str]] | None:
    """``(start, end, label)`` of each removed-value phase of ``test`` to delete, or
    ``None`` when the test cannot be cut. ``stubs`` are its setter writes, each of
    which must be one :mod:`flag_cleanup.go_setters` decided (``decided``) of a
    proven store's setter method (``store_names``)."""
    if treatment or not stubs or not all(
        (s.start_byte, s.end_byte) in decided and _method(s) in store_names for s, _ in stubs
    ):
        return None
    body = _body_list(test)
    if body is None:
        return None
    siblings = [c for c in body.named_children if c.type != "comment"]
    ids = {c.id for c in siblings}
    if any(s.id not in ids for s, _ in stubs):
        return None
    order = sorted(doubles, key=lambda n: n.start_byte)
    found: list[tuple[int, int, str]] = []
    for write, value in stubs:
        if value == treatment:
            continue
        later = [n for n in order if n.start_byte >= write.end_byte and test.start_byte <= n.start_byte < test.end_byte]
        back = later[0] if later else None
        if back is None:
            end = body.end_byte
        elif back.id not in ids or not any(s.id == back.id and v == treatment for s, v in stubs) or _entry(back) != _entry(write):
            return None
        else:
            end = back.start_byte
        phase = [c for c in siblings if write.start_byte <= c.start_byte and c.end_byte <= end]
        after = [c for c in siblings if c.start_byte >= end]
        before = [c for c in siblings if c.end_byte <= write.start_byte]
        if any(n.type in _JUMPS for c in phase for n in _walk(c)):
            return None
        declared = set().union(*(_declared(c) for c in phase))
        if any(_text(n) in declared for n in _identifiers(after)):
            return None
        literals = [n for n in _walk(test) if n.type == "func_literal"]
        for written in _assigned(phase):
            if any(_text(n) == written for n in _identifiers(literals)):
                return None
            if not _reassigned_first(written, after):
                return None
        earlier = set().union(*(_declared(c) for c in before))
        inside = {_text(n) for n in _identifiers(phase)}
        outside = {_text(n) for n in _identifiers(before + after) if not _is_declaration_name(n)}
        if any(n in inside and n not in outside for n in earlier):
            return None
        if not _allowed(test, phase, after, write, {s.id for s, _ in stubs}, checkout):
            return None
        text = " ".join(_text(write).split())
        found.append((write.start_byte, phase[-1].end_byte, f"{name or 'test'}: {text}"))
    return found or None


def _method(statement: Node) -> str | None:
    """``M`` of a statement ``x.M(…)``."""
    call = statement.named_children[0] if statement.type == "expression_statement" and statement.named_children else None
    function = call.child_by_field_name("function") if call is not None and call.type == "call_expression" else None
    field = function.child_by_field_name("field") if function is not None and function.type == "selector_expression" else None
    return None if field is None else _text(field)


def _is_declaration_name(node: Node) -> bool:
    """Whether ``node`` is the name a ``:=``/``var``/``const`` declares, not a use."""
    parent = node.parent
    if parent is None:
        return False
    if parent.type in ("var_spec", "const_spec"):
        return any(n.id == node.id for n in parent.children_by_field_name("name"))
    if parent.type == "expression_list" and parent.parent is not None and parent.parent.type == "short_var_declaration":
        left = parent.parent.child_by_field_name("left")
        return left is not None and left.id == parent.id
    return False


# -- what a phase may hold: a closed allowlist ------------------------------------------

#: ``t.<method>`` calls a phase may make: they report, and change nothing the rest of the
#: test reads.
_T_ASSERTIONS = frozenset({"Error", "Errorf", "Fatal", "Fatalf", "Log", "Logf", "Helper"})
_TESTIFY = ("github.com/stretchr/testify/assert", "github.com/stretchr/testify/require")
#: testify functions that never call an argument: they compare values (``reflect``), or
#: walk an error's own chain (``ErrorIs``/``ErrorAs``/``ErrorContains`` call the error's
#: ``Is``/``As``/``Unwrap``/``Error`` methods, the residue a phase-owned result carries).
_TESTIFY_CALLS = re.compile(
    r"(?:Equal|EqualValues|NotEqual|True|False|Nil|NotNil|NoError|Error|ErrorIs|ErrorAs|ErrorContains"
    r"|Len|Contains|NotContains|Empty|NotEmpty|ElementsMatch|Greater|GreaterOrEqual|Less|LessOrEqual"
    r"|Zero|NotZero|Same|IsType)f?"
)
_LITERALS = frozenset(
    {
        "interpreted_string_literal", "raw_string_literal", "int_literal", "float_literal",
        "imaginary_literal", "rune_literal", "true", "false", "nil",
    }
)


class _Package:
    """The test's package and the checkout: helpers and constants it may name."""

    def __init__(self, checkout: tuple[str, str] | None) -> None:
        self.checkout = checkout
        self._files: dict[Path, tuple[Node, str, dict[str, str]]] | None = None
        self._helpers: dict[str, bool] = {}
        self._packages = None

    def files(self) -> dict[Path, tuple[Node, str, dict[str, str]]]:
        """path -> (root, package clause, imports) for the ``.go`` files of the test's
        directory declaring the test file's package."""
        if self._files is None:
            self._files = {}
            if self.checkout is not None:
                from flag_cleanup import go_module, syntax

                here = Path(self.checkout[1])
                clause = None
                found: dict[Path, tuple[Node, str | None, dict[str, str]]] = {}
                for file in sorted(here.parent.glob("*.go")):
                    try:
                        tree = syntax._parse(file.read_text(encoding="utf-8"), "go")
                    except (OSError, UnicodeDecodeError):
                        continue
                    found[file] = (tree, go_module.package_clause(tree), _import_names(tree))
                    if file == here:
                        clause = found[file][1]
                self._files = {f: (r, c, i) for f, (r, c, i) in found.items() if c is not None and c == clause}
        return self._files

    def declarations(self, name: str) -> list[Node]:
        """Every package-level declaration site of ``name`` in the package."""
        sites: list[Node] = []
        for root, _clause, _imports in self.files().values():
            for node in root.named_children:
                if node.type in ("function_declaration",):
                    found = node.child_by_field_name("name")
                    if found is not None and _text(found) == name:
                        sites.append(node)
                elif node.type in ("var_declaration", "const_declaration", "type_declaration"):
                    for spec in _walk(node):
                        if spec.type in ("var_spec", "const_spec", "type_spec") and any(
                            _text(n) == name for n in spec.children_by_field_name("name")
                        ):
                            sites.append(spec)
        return sites

    def const(self, name: str) -> bool:
        """``name`` is a constant of the package, declared once, that formatting cannot
        run code for (:func:`_inert_const`)."""
        return _inert_const([r for r, _c, _i in self.files().values()], name)

    def imported_const(self, root: Node, qualifier: str, name: str) -> bool:
        """``qualifier.name`` is a constant, declared once, of a package of the checkout
        the file ``root`` imports, that formatting cannot run code for
        (:func:`_inert_const`)."""
        if self.checkout is None:
            return False
        from flag_cleanup import go_module, go_scope, source_index

        here = Path(self.checkout[1]).resolve()
        if self._packages is None:
            # The checkout's root, not the configured directory: a `go.mod` above
            # that directory still decides what an import names.
            self._packages = go_scope.Packages(Path(source_index.checkout_root(self.checkout[0])))
        packages = self._packages
        file = go_scope.File(
            here, root, here.parent, go_module.package_clause(root),
            go_module.module_of(here.parent, packages.stop), "",
        )
        target = packages.imported(file, qualifier)
        if target is None:
            return False
        return _inert_const([f.root for f in packages.package(target.directory, target.clause)], name)

    def helper(self, name: str) -> tuple[Node, str, set[str], dict[str, str]] | None:
        """The package's one function ``name`` taking a ``*testing.T`` first, its file's
        root, its ``t``, and its file's imports; ``None`` for anything else."""
        sites = self.declarations(name)
        if len(sites) != 1 or sites[0].type != "function_declaration":
            return None
        function = sites[0]
        if function.child_by_field_name("type_parameters") is not None:
            return None
        root = _root(function)
        imports = next((i for r, _c, i in self.files().values() if r.id == root.id), None)
        t = _test_parameter_first(function)
        if t is None or imports is None:
            return None
        return function, t, _parameter_names(function), imports


class _Rules:
    """The allowlist, for one function body (the test, or a helper it calls)."""

    def __init__(self, package: _Package, root: Node, t: str, imports: Mapping[str, str], depth: int = 0) -> None:
        self.package = package
        self.root = root
        self.t = t
        self.imports = imports
        self.testify = {name for name, target in imports.items() if target in _TESTIFY}
        self.depth = depth

    def value(self, node: Node, owned: set[str]) -> bool:
        """A literal, ``t``, an owned name or a constant, or one built from those by
        selectors, ``&``, ``!``, ``-``, parentheses and binary operators: nothing that
        calls, and no other name."""
        kind = node.type
        if kind in _LITERALS:
            return True
        if kind == "identifier":
            name = _text(node)
            return name == self.t or name in owned or self.package.const(name)
        if kind == "parenthesized_expression":
            return all(self.value(c, owned) for c in node.named_children)
        if kind == "selector_expression":
            operand, field = node.child_by_field_name("operand"), node.child_by_field_name("field")
            if operand is None or field is None or field.type != "field_identifier":
                return False
            if operand.type == "identifier" and _text(operand) in self.imports and _text(operand) not in owned:
                return self.package.imported_const(self.root, _text(operand), _text(field))
            return self.value(operand, owned) and operand.type != "call_expression"
        if kind == "unary_expression":
            operator = node.child_by_field_name("operator")
            operand = node.child_by_field_name("operand")
            return operator is not None and _text(operator) in ("&", "!", "-") and operand is not None and self.value(
                operand, owned
            )
        if kind == "binary_expression":
            left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
            return left is not None and right is not None and self.value(left, owned) and self.value(right, owned)
        return False

    def assertion(self, call: Node, owned: set[str]) -> bool:
        """``t.<report>(…)``, an allowlisted testify call, or a helper of the package
        that passes this allowlist with its parameters owned; every argument a
        :meth:`value`."""
        if call.type != "call_expression" or call.child_by_field_name("type_arguments") is not None:
            return False
        function = call.child_by_field_name("function")
        arguments = call.child_by_field_name("arguments")
        if function is None or arguments is None:
            return False
        args = [a for a in arguments.named_children if a.type != "comment"]
        if any(a.type == "variadic_argument" for a in args) or not all(self.value(a, owned) for a in args):
            return False
        if function.type == "selector_expression":
            operand, field = function.child_by_field_name("operand"), function.child_by_field_name("field")
            if operand is None or field is None or operand.type != "identifier" or _text(operand) in owned:
                return False
            if _text(operand) == self.t:
                return _text(field) in _T_ASSERTIONS
            return _text(operand) in self.testify and bool(_TESTIFY_CALLS.fullmatch(_text(field)))
        if function.type == "identifier" and self.depth == 0:
            return self._helper(_text(function))
        return False

    def _helper(self, name: str) -> bool:
        cached = self.package._helpers.get(name)
        if cached is not None:
            return cached
        self.package._helpers[name] = False  # a recursive helper is not one
        found = self.package.helper(name)
        ok = False
        if found is not None:
            function, t, parameters, imports = found
            body = function.child_by_field_name("body")
            rules = _Rules(self.package, _root(function), t, imports, self.depth + 1)
            # Its `t` stays `t` (an owned name is never a method receiver here).
            ok = body is not None and rules.body(_block_statements(body), set(parameters) - {t})
        self.package._helpers[name] = ok
        return ok

    def body(self, statements: list[Node], owned: set[str]) -> bool:
        """A helper's body: assertions, ``if``s of them, and ``var x T`` with no value."""
        for statement in statements:
            if statement.type == "var_declaration":
                specs = [n for n in _walk(statement) if n.type == "var_spec"]
                if not specs or any(s.child_by_field_name("value") is not None for s in specs):
                    return False
                owned |= {_text(n) for s in specs for n in s.children_by_field_name("name")}
            elif not self.statement(statement, owned):
                return False
        return True

    def statement(self, statement: Node, owned: set[str]) -> bool:
        """An assertion statement, or ``if <value> { <assertions> }`` with no
        initializer and no ``else``."""
        if statement.type == "expression_statement":
            call = statement.named_children[0] if statement.named_children else None
            return call is not None and self.assertion(call, owned)
        if statement.type == "if_statement":
            condition = statement.child_by_field_name("condition")
            block = statement.child_by_field_name("consequence")
            if (
                statement.child_by_field_name("initializer") is not None
                or statement.child_by_field_name("alternative") is not None
                or condition is None or block is None or not self.value(condition, owned)
            ):
                return False
            return all(self.statement(c, owned) for c in _block_statements(block))
        return False


def _allowed(
    test: Node, phase: list[Node], after: list[Node], write: Node, own_writes: set[int],
    checkout: tuple[str, str] | None,
) -> bool:
    """Whether every statement of ``phase`` is on a closed allowlist, so deleting it
    cannot be noticed by the rest of the test:

    * a write of this flag to the store (one of ``own_writes``);
    * ``x… = <service call>`` / ``x… := <service call>`` binding only ``_`` and names
      dead after the phase, which the phase then OWNS;
    * an assertion: ``t.Error/Errorf/Fatal/Fatalf/Log/Logf/Helper``, a testify
      ``assert``/``require`` function of :data:`_TESTIFY_CALLS` (never one that calls an
      argument: no ``Eventually``, ``NotPanics``, ``Condition``), or a function of the
      test's package whose body passes this allowlist with its parameters owned; every
      argument a literal, ``t``, an owned name, a constant (of the package, or of a
      package of the checkout), or built from those without a call;
    * ``if <such a value> { <assertions> }``, no initializer, no ``else``.

    Anything else refuses: any other call, any other ``t.`` method, a package or imported
    name that is not a constant, a function value, a call nested in an argument.

    The service under test is a method call on a field of the value that holds the store
    (``ti.svc`` beside ``ti.flags``) the test also makes outside the phase, as a statement
    of its own body (alone, or the one value of an assignment): the same callee path and
    the same argument nodes, token by token with comments dropped (:func:`_call_key`),
    where it runs whenever the phase does (:func:`_runs_with_phase`, :func:`_ends_test`),
    and naming nothing the body rebinds (:func:`_rebound`, :func:`_call_names`): the
    removed-value run of the very action the test repeats with the kept value. That is
    an accepted residue, not a proof: the repeat is taken to stand for the cut call, so
    a lasting change the cut call makes that a later statement observes (a row it
    writes, a counter it bumps, a second call that then behaves differently) is not
    modelled, nor what its arguments do, nor what a method of its result does when an
    assertion reads it (``%v`` calls ``String()``, ``ErrorIs`` calls ``Is``): the same
    residue a C# phase cut accepts."""
    t = _test_parameter(test)
    store = _store_receiver(write)
    if t is None or store is None or "." not in store or checkout is None:
        return False
    holder = store.split(".", 1)[0]
    dead = _dead_names(test, phase, after)
    body = _body_list(test)
    inside = {c.id for c in phase}
    # The calls the test makes, as whole statements of its own body, outside the phase:
    # never a mention in a comment, a string, a nested argument or a function literal;
    # only where it runs whenever the phase runs (:func:`_runs_with_phase`); and only
    # over names bound once (:func:`_rebound`), so it runs on the same service with the
    # same arguments.
    statements = [c for c in (body.named_children if body is not None else []) if c.type != "comment"]
    testing = _derived({t}, body) if body is not None else {t}
    testify = {name for name, target in _import_names(_root(test)).items() if target in _TESTIFY}
    reachable = _runs_with_phase(statements, inside, testing, testify)
    rebound = _rebound(body) if body is not None else set()
    outside = {
        key
        for c in reachable
        if c.id not in inside
        for call in [_statement_call(c)]
        if call is not None and (key := _call_key(call)) is not None and not (_call_names(call) & rebound)
    }
    root = _root(test)
    rules = _Rules(_Package(checkout), root, t, _import_names(root))
    owned: set[str] = set()

    def service(call: Node) -> bool:
        function = call.child_by_field_name("function")
        if call.type != "call_expression" or function is None or function.type != "selector_expression":
            return False
        operand = function.child_by_field_name("operand")
        if operand is None or operand.type != "selector_expression" or "".join(_text(operand).split()) == store:
            return False
        base = operand.child_by_field_name("operand")
        if base is None or base.type != "identifier" or _text(base) != holder:
            return False
        key = _call_key(call)
        return key is not None and key in outside

    for statement in phase:
        if statement.id in own_writes:
            continue
        if statement.type in ("assignment_statement", "short_var_declaration"):
            operator = next((c for c in statement.children if not c.is_named), None)
            left, right = statement.child_by_field_name("left"), statement.child_by_field_name("right")
            if operator is None or _text(operator) not in ("=", ":=") or left is None or right is None:
                return False
            names = [n for n in left.named_children if n.type != "comment"]
            if any(n.type != "identifier" or (_text(n) != "_" and _text(n) not in dead) for n in names):
                return False
            values = [v for v in right.named_children if v.type != "comment"]
            if len(values) != 1 or not service(values[0]):
                return False
            owned |= {_text(n) for n in names if _text(n) != "_"}
            continue
        if not rules.statement(statement, owned):
            return False
    return True


#: Calls that end a test whether or not it fails (``t.Skip``, ``os.Exit``,
#: ``runtime.Goexit``, ``panic``): reached inside a condition on a passing run too.
_LEAVING_CALLS = frozenset({"Skip", "Skipf", "SkipNow", "Goexit", "Exit", "panic"})
#: Calls that end a test only by failing it: they end the reachable prefix only as a
#: top-level statement of their own (a conditional one fires on a failing run only).
_FAILING_CALLS = frozenset({"Fatal", "Fatalf", "FailNow"})


def _call_name(call: Node) -> str | None:
    function = call.child_by_field_name("function")
    if function is None:
        return None
    if function.type == "identifier":
        return _text(function)
    if function.type == "selector_expression" and (field := function.child_by_field_name("field")) is not None:
        return _text(field)
    return None


def _runs_with_phase(statements: list[Node], inside: set[int], testing: set[str], testify: set[str]) -> list[Node]:
    """The top-level statements of the body that run whenever the phase (``inside``)
    runs. One BEFORE the phase does, straight-line: an exit before it skips the phase
    too, one between it and the phase skips only the phase, which is cut anyway; unless
    the body holds a ``goto`` (outside function literals), which could jump over it to
    the phase. One AFTER the phase does only when no statement between the phase and it
    can end a passing run (:func:`_ends_test`)."""
    positions = [i for i, c in enumerate(statements) if c.id in inside]
    if not positions:
        return []
    first, last = positions[0], positions[-1]
    jumps = any(
        n.type == "goto_statement" and not any(a.type == "func_literal" for a in _ancestors_to(n, s))
        for s in statements for n in _nodes(s)
    )
    before = [] if jumps else statements[:first]
    after = list(itertools.takewhile(lambda c: not _ends_test(c, testing, testify), statements[last + 1 :]))
    return before + after


def _ancestors_to(node: Node, top: Node):
    """``node``'s ancestors up to and including ``top``."""
    parent = node.parent
    while parent is not None:
        yield parent
        if parent.id == top.id:
            return
        parent = parent.parent


#: Methods of the test's ``*testing.T`` that cannot end a passing run (``Fatal*`` and
#: ``FailNow`` end only a failing one; a lone top-level one is caught as such).
_TESTING_SAFE = frozenset({
    "Error", "Errorf", "Fatal", "Fatalf", "Fail", "FailNow", "Log", "Logf", "Helper", "Name", "Cleanup",
    "TempDir", "Setenv", "Context", "Deadline", "Parallel",
})


def _derived(seeds: set[str], body: Node) -> set[str]:
    """``seeds`` and every name the body binds or assigns from an expression naming one
    of them (``tb := t``, ``ctx := t.Context()``), to a fixed point."""
    names = set(seeds)
    while True:
        grown = set(names)
        for node in _nodes(body):
            if node.type in ("short_var_declaration", "assignment_statement"):
                left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
            elif node.type == "var_spec":
                left, right = node, node.child_by_field_name("value")
            else:
                continue
            if right is None or not any(n.type == "identifier" and _text(n) in names for n in _nodes(right)):
                continue
            targets = node.children_by_field_name("name") if node.type == "var_spec" else (left.named_children if left is not None else [])
            grown |= {_text(n) for n in targets if n.type == "identifier" and _text(n) != "_"}
        if grown == names:
            return names
        names = grown


def _hands_test(call: Node, testing: set[str], testify: set[str]) -> bool:
    """``call`` hands the test's ``*testing.T`` (or a name derived from it) to code that
    may end a passing run: as its receiver or in an argument (outside a function
    literal), unless it is a method of :data:`_TESTING_SAFE` on it or a testify
    ``assert``/``require`` function."""
    function = call.child_by_field_name("function")
    arguments = call.child_by_field_name("arguments")
    if function is not None and function.type == "selector_expression":
        operand, field = function.child_by_field_name("operand"), function.child_by_field_name("field")
        if operand is not None and operand.type == "identifier" and field is not None:
            if _text(operand) in testify:
                return False
            if _text(operand) in testing and _text(field) in _TESTING_SAFE:
                return False
    if _root_name(function) in testing:
        return True
    stack = [] if arguments is None else [arguments]
    while stack:
        node = stack.pop()
        if node.type == "func_literal":
            continue
        if node.type == "identifier" and _text(node) in testing:
            return True
        stack.extend(node.children)
    return False


def _ends_test(statement: Node, testing: set[str] = frozenset(), testify: set[str] = frozenset()) -> bool:
    """Whether a top-level statement of the test body can stop a PASSING run of the test
    from reaching the statements after it, so nothing after it is known to run: one
    holding, at any depth outside a function literal, a ``return`` or ``goto``, a
    ``break``/``continue`` to a label outside the statement, a call named in
    :data:`_LEAVING_CALLS`, or a call handing the test's ``t`` (or a name derived from
    it) to code that may skip it (:func:`_hands_test`: ``skipIf(t)``, ``t.Run``); or,
    alone as the statement, a call named in :data:`_FAILING_CALLS`.
    ``if err != nil { t.Fatal(err) }`` does not end it."""
    call = _statement_call(statement) if statement.type == "expression_statement" else None
    if call is not None and _call_name(call) in _FAILING_CALLS:
        return True
    stack = [statement]
    while stack:
        node = stack.pop()
        if node.type == "func_literal":
            continue
        if node.type in ("return_statement", "goto_statement"):
            return True
        if node.type in ("break_statement", "continue_statement") and _leaves(node, statement):
            return True
        if node.type == "call_expression" and (_call_name(node) in _LEAVING_CALLS or _hands_test(node, testing, testify)):
            return True
        stack.extend(node.children)
    return False


def _leaves(jump: Node, statement: Node) -> bool:
    """A labeled ``break``/``continue`` whose label names no statement inside
    ``statement`` (the top-level statement, itself included)."""
    label = next((c for c in jump.named_children if c.type == "label_name"), None)
    if label is None:
        return False
    node: Node | None = jump
    while node is not None:
        if node.type == "labeled_statement":
            name = node.child_by_field_name("label")
            if name is not None and _text(name) == _text(label):
                return False
        if node.id == statement.id:
            return True
        node = node.parent
    return True


def _nodes(node: Node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(current.children)


def _root_name(node: Node | None) -> str | None:
    """The identifier an lvalue or ``&`` operand is rooted in (``x``, ``x.f``, ``x[i]``,
    ``*x``, ``(x)``)."""
    while node is not None:
        if node.type == "identifier":
            return _text(node)
        if node.type in ("selector_expression", "index_expression", "slice_expression"):
            node = node.child_by_field_name("operand")
        elif node.type == "unary_expression":
            node = node.child_by_field_name("operand")
        elif node.type == "parenthesized_expression":
            node = next((c for c in node.named_children if c.type != "comment"), None)
        else:
            return None
    return None


def _rebound(body: Node) -> set[str]:
    """Names the test body binds more than once or writes after binding: declared twice
    (``:=``, ``var``, ``const``, a ``range``/``select`` binding, a function literal's
    parameter, a type switch alias), or assigned (whole or through a field, index or
    pointer), incremented, decremented or address-taken anywhere in it, function
    literals included. A name the body never declares (a parameter, a package name)
    counts once any of those writes reaches it."""
    declared: dict[str, int] = {}
    written: set[str] = set()
    for node in _nodes(body):
        kind = node.type
        if kind in ("var_spec", "const_spec", "parameter_declaration", "variadic_parameter_declaration"):
            for name in node.children_by_field_name("name"):
                if name.type == "identifier":
                    declared[_text(name)] = declared.get(_text(name), 0) + 1
        elif kind in ("short_var_declaration", "range_clause", "receive_statement", "type_switch_statement"):
            left = node.child_by_field_name("left") or node.child_by_field_name("alias")
            binds = kind in ("short_var_declaration", "type_switch_statement") or any(c.type == ":=" for c in node.children)
            for target in [] if left is None else [c for c in left.named_children if c.type != "comment"]:
                if binds and target.type == "identifier":
                    declared[_text(target)] = declared.get(_text(target), 0) + 1
                elif (name := _root_name(target)) is not None:
                    written.add(name)
        elif kind == "assignment_statement":
            left = node.child_by_field_name("left")
            for target in [] if left is None else [c for c in left.named_children if c.type != "comment"]:
                if (name := _root_name(target)) is not None:
                    written.add(name)
        elif kind in ("inc_statement", "dec_statement"):
            target = next((c for c in node.named_children if c.type != "comment"), None)
            if (name := _root_name(target)) is not None:
                written.add(name)
        elif kind == "unary_expression":
            operator = node.child_by_field_name("operator")
            if operator is not None and _text(operator) == "&" and (name := _root_name(node.child_by_field_name("operand"))) is not None:
                written.add(name)
    written.discard("_")
    return written | {name for name, count in declared.items() if count > 1}


def _call_names(call: Node) -> set[str]:
    """The receiver path's root identifier and every identifier in the arguments."""
    function = call.child_by_field_name("function")
    arguments = call.child_by_field_name("arguments")
    names = {name} if (name := _root_name(function)) is not None else set()
    if arguments is not None:
        names |= {_text(n) for n in _nodes(arguments) if n.type == "identifier"}
    return names


def _statement_call(statement: Node) -> Node | None:
    """The call a statement of a body makes as a whole: ``f(…)`` alone, or the one value
    of an ``=``/``:=`` assignment."""
    if statement.type == "expression_statement":
        named = [c for c in statement.named_children if c.type != "comment"]
        return named[0] if len(named) == 1 and named[0].type == "call_expression" else None
    if statement.type in ("assignment_statement", "short_var_declaration"):
        right = statement.child_by_field_name("right")
        values = [] if right is None else [v for v in right.named_children if v.type != "comment"]
        return values[0] if len(values) == 1 and values[0].type == "call_expression" else None
    return None


def _tokens(node: Node) -> tuple[str, ...]:
    """The leaf tokens of ``node``, comments dropped."""
    if node.type == "comment":
        return ()
    if node.child_count == 0:
        return (_text(node),)
    return tuple(t for c in node.children for t in _tokens(c))


def _call_key(call: Node) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]] | None:
    """A call's callee path (``a.b.M``, identifiers and fields only) and its arguments'
    tokens; ``None`` for any other callee."""
    function = call.child_by_field_name("function")
    arguments = call.child_by_field_name("arguments")
    if call.type != "call_expression" or function is None or arguments is None:
        return None
    if call.child_by_field_name("type_arguments") is not None:
        return None
    path: list[str] = []
    node: Node | None = function
    while node is not None and node.type == "selector_expression":
        field = node.child_by_field_name("field")
        if field is None or field.type != "field_identifier":
            return None
        path.append(_text(field))
        node = node.child_by_field_name("operand")
    if node is None or node.type != "identifier":
        return None
    path.append(_text(node))
    return tuple(reversed(path)), tuple(_tokens(a) for a in arguments.named_children if a.type != "comment")


# -- constants formatting cannot run code for --------------------------------------------

#: Go's predeclared basic types: no methods.
_BASIC_TYPES = frozenset(
    {
        "bool", "string", "byte", "rune", "int", "int8", "int16", "int32", "int64", "uint", "uint8",
        "uint16", "uint32", "uint64", "uintptr", "float32", "float64", "complex64", "complex128",
    }
)
#: Methods ``fmt`` (and testify, through it) calls on a value it formats.
_FORMAT_METHODS = frozenset({"String", "Error", "Format", "GoString"})
_CONST_LITERALS = frozenset(
    {"interpreted_string_literal", "raw_string_literal", "int_literal", "float_literal", "imaginary_literal",
     "rune_literal", "true", "false", "iota"}
)


def _const_sites(roots: list[Node], name: str) -> list[Node]:
    """Every package-level declaration of ``name`` in ``roots``."""
    sites: list[Node] = []
    for root in roots:
        for node in root.named_children:
            if node.type == "function_declaration":
                found = node.child_by_field_name("name")
                if found is not None and _text(found) == name:
                    sites.append(node)
            elif node.type in ("var_declaration", "const_declaration", "type_declaration"):
                for spec in _walk(node):
                    if spec.type in ("var_spec", "const_spec", "type_spec", "type_alias") and any(
                        _text(n) == name for n in spec.children_by_field_name("name")
                    ):
                        sites.append(spec)
    return sites


def _inert_const(roots: list[Node], name: str, depth: int = 0) -> bool:
    """``name`` is a constant, declared once in the package of ``roots``, whose type has
    no method formatting calls: untyped (built of literals, ``iota``, operators and such
    constants), a predeclared basic type, or a type of the package declared over one
    with no ``String``, ``Error``, ``Format`` or ``GoString`` method. A type of another
    package is never proven."""
    if depth > 8:
        return False
    sites = _const_sites(roots, name)
    if len(sites) != 1 or sites[0].type != "const_spec":
        return False
    spec = sites[0]
    declaration = spec.parent
    while declaration is not None and declaration.type != "const_declaration":
        declaration = declaration.parent
    if declaration is None:
        return False
    # A spec with no value repeats the type and values of the last one that has them.
    written: tuple[Node | None, Node | None] = (None, None)
    for other in sorted((n for n in _walk(declaration) if n.type == "const_spec"), key=lambda n: n.start_byte):
        if other.child_by_field_name("value") is not None:
            written = (other.child_by_field_name("type"), other.child_by_field_name("value"))
        if other.id == spec.id:
            break
    kind, values = written
    if values is None:
        return False
    if kind is not None:
        return _inert_type(roots, kind)
    names = [_text(n) for n in spec.children_by_field_name("name") if n.type == "identifier"]
    expressions = [v for v in values.named_children if v.type != "comment"] if values.type == "expression_list" else [values]
    if name not in names or len(expressions) != len(names):
        return False
    return _untyped(roots, expressions[names.index(name)], depth)


def _untyped(roots: list[Node], node: Node, depth: int) -> bool:
    kind = node.type
    if kind in _CONST_LITERALS:
        return True
    if kind == "identifier":
        return _text(node) == "iota" or _inert_const(roots, _text(node), depth + 1)
    if kind in ("parenthesized_expression", "unary_expression", "binary_expression"):
        return all(_untyped(roots, c, depth) for c in node.named_children)
    return False


def _inert_type(roots: list[Node], kind: Node) -> bool:
    if kind.type != "type_identifier":
        return False
    name = _text(kind)
    sites = _const_sites(roots, name)
    if not sites:
        return name in _BASIC_TYPES
    if len(sites) != 1 or sites[0].type != "type_spec" or sites[0].child_by_field_name("type_parameters") is not None:
        return False
    underlying = sites[0].child_by_field_name("type")
    if underlying is None or underlying.type != "type_identifier" or _text(underlying) not in _BASIC_TYPES:
        return False
    if _const_sites(roots, _text(underlying)):
        return False
    for root in roots:
        for node in root.named_children:
            if node.type != "method_declaration":
                continue
            method = node.child_by_field_name("name")
            receiver = node.child_by_field_name("receiver")
            if method is None or receiver is None or _text(method) not in _FORMAT_METHODS:
                continue
            if any(t.type == "type_identifier" and _text(t) == name for t in _walk(receiver)):
                return False
    return True


def _block_statements(block: Node) -> list[Node]:
    found: list[Node] = []
    for c in block.named_children:
        if c.type == "statement_list":
            found += [s for s in c.named_children if s.type != "comment"]
        elif c.type != "comment":
            found.append(c)
    return found


def _root(node: Node) -> Node:
    while node.parent is not None:
        node = node.parent
    return node


def _test_parameter(test: Node) -> str | None:
    """The name of the test function's ``*testing.T`` parameter."""
    parameters = test.child_by_field_name("parameters")
    for p in parameters.named_children if parameters is not None else []:
        kind = p.child_by_field_name("type")
        names = p.children_by_field_name("name")
        if kind is not None and "".join(_text(kind).split()) == "*testing.T" and len(names) == 1:
            return _text(names[0])
    return None


def _test_parameter_first(function: Node) -> str | None:
    """The name of ``function``'s FIRST parameter, when it is one ``*testing.T``."""
    parameters = function.child_by_field_name("parameters")
    params = [p for p in (parameters.named_children if parameters is not None else []) if p.type != "comment"]
    if not params or params[0].type != "parameter_declaration":
        return None
    kind = params[0].child_by_field_name("type")
    names = params[0].children_by_field_name("name")
    if kind is None or "".join(_text(kind).split()) != "*testing.T" or len(names) != 1:
        return None
    return _text(names[0])


def _parameter_names(function: Node) -> set[str]:
    parameters = function.child_by_field_name("parameters")
    return {
        _text(n)
        for p in (parameters.named_children if parameters is not None else [])
        if p.type == "parameter_declaration"
        for n in p.children_by_field_name("name")
    }


def _import_names(root: Node) -> dict[str, str]:
    """name -> import path for each import of the file (a dot or blank import is none)."""
    found: dict[str, str] = {}
    for spec in (n for n in _walk(root) if n.type == "import_spec"):
        target = spec.child_by_field_name("path")
        alias = spec.child_by_field_name("name")
        if target is None:
            continue
        value = _text(target).strip('"`')
        name = _text(alias) if alias is not None else value.rsplit("/", 1)[-1]
        if name not in (".", "_"):
            found[name] = value
    return found


def _store_receiver(write: Node) -> str | None:
    call = write.named_children[0] if write.type == "expression_statement" and write.named_children else None
    function = call.child_by_field_name("function") if call is not None and call.type == "call_expression" else None
    operand = function.child_by_field_name("operand") if function is not None and function.type == "selector_expression" else None
    return None if operand is None else "".join(_text(operand).split())


def _dead_names(test: Node, phase: list[Node], after: list[Node]) -> set[str]:
    """Local names of the test whose value at the end of the phase is never read:
    declared in the phase and not spelled after it, or assigned afresh after it before
    any read. Never a name a function literal of the test spells."""
    parameters = test.child_by_field_name("parameters")
    local = {_text(n) for p in (parameters.named_children if parameters is not None else []) for n in p.children_by_field_name("name")}
    body = _body_list(test)
    for c in body.named_children if body is not None else []:
        local |= _declared(c)
    literal_names = {_text(n) for n in _identifiers([n for n in _walk(test) if n.type == "func_literal"])}
    spelled_after = {_text(n) for n in _identifiers(after)}
    found: set[str] = set()
    for name in local - literal_names:
        if name not in spelled_after or _reassigned_first(name, after):
            found.add(name)
    return found
