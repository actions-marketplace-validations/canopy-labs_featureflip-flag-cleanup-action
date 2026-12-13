"""Calls into the checkout that do no work, so a fold may drop them.

The fold replaces a whole read, and :mod:`flag_cleanup.go_read_effects` keeps
the receivers and arguments that call something as ``_ = <expr>``, because a
call can do anything. A call whose callee is proven to only READ does nothing
the program could miss, and it folds with the read like a field or a name does:
``featureflags.ClientFor(cfg.Context().Platform)`` is no more work than
``cfg.Platform``.

The proof is closed, never a heuristic about names:

- the callee is resolved statically to ONE declaration of this checkout: a
  function of the file's own package (``f(…)``), a function of a package of the
  checkout imported by the file (``pkg.F(…)``, through
  :meth:`go_scope.Packages.imported`), or a method declared on the named struct
  type of the receiver (``x.M(…)``, the receiver's type read from its
  declaration by :meth:`go_scope.Packages.static_type`). A local binding of the
  callee's name, an interface or any other receiver type, a generic call's type
  arguments, or a name declared more than once (build-constrained twins) is no
  proof;
- its body holds only ``return``, ``if`` and expression ``switch`` statements
  (without initializers) and blocks of those, over expressions on a CLOSED
  allowlist (:meth:`Checker._expression`): literals; parameters, the receiver,
  named results and package-level names (reading one neither panics nor works);
  ``pkg.Name``; a field selector ``x.F`` with ``F`` a field of ``x``'s declared
  struct (never a method value); ``T{…}`` of a checkout struct or a slice literal
  of those, and its address; ``+``, ``-``, ``*``, ``&&``, ``||``, ``!``;
  comparisons against ``nil`` or between proven basic types (or named types over
  them), so no interface comparison; a map read whose map is proven (a receiver
  field or parameter declared ``map[K]…``) with ``K`` basic; ``len``; a
  conversion to a basic type; and calls of functions this same proof holds for,
  at most :data:`_DEPTH` calls deep and never through a cycle. Anything else,
  an unproven type included, is not pure;
- a method with a value receiver is reached only through an operand proven
  not a pointer: copying ``*p`` for the call panics on a nil ``p``.

What a dropped proven call could still have done is panic on a nil pointer
through a field selector, which is what a dropped field receiver already does
(see :func:`go_read_effects.does_work`).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from tree_sitter import Node

from flag_cleanup import go_module, go_scope

#: How many proven calls deep a callee's body may call another proven callee.
_DEPTH = 4

#: The statements a body that only reads may hold.
_STATEMENTS = frozenset(
    {
        "block", "statement_list", "return_statement", "if_statement", "expression_switch_statement",
        "expression_case", "default_case", "comment", "empty_statement",
    }
)


#: Go's basic types: comparing two of these never panics, converting to one neither.
_BASIC = frozenset(
    {
        "string", "bool", "byte", "rune", "int", "int8", "int16", "int32", "int64", "uint", "uint8",
        "uint16", "uint32", "uint64", "uintptr", "float32", "float64", "complex64", "complex128",
    }
)

#: Expressions that are values outright.
_LITERALS = frozenset(
    {
        "interpreted_string_literal", "raw_string_literal", "int_literal", "float_literal",
        "imaginary_literal", "rune_literal", "true", "false", "nil",
    }
)


def _text(node: Node) -> str:
    return node.text.decode("utf-8")


class Checker:
    """Proves calls pure for one run over one checkout; answers are cached by
    callee declaration, so a pass and its gate agree."""

    def __init__(self, repo_dir: str | None) -> None:
        self.packages = None if repo_dir is None else go_scope.Packages(Path(repo_dir))
        self._bodies: dict[tuple[str, int], bool] = {}

    def predicate(self, path: str | None, root: Node, source: str) -> Callable[[Node], bool] | None:
        """Whether a call of ``root`` (the file ``path`` holding ``source``) is
        proven to do no work; ``None`` when nothing can be proven there."""
        if self.packages is None or path is None:
            return None
        resolved = Path(path).resolve()
        directory = resolved.parent
        file = go_scope.File(
            resolved, root, directory, go_module.package_clause(root),
            go_module.module_of(directory, self.packages.stop), source,
        )
        memo: dict[int, bool] = {}

        def pure(call: Node) -> bool:
            if call.id not in memo:
                memo[call.id] = self._call(call, file, 0, frozenset())
            return memo[call.id]

        return pure

    def _call(self, call: Node, file: go_scope.File, depth: int, visiting: frozenset[tuple[str, int]]) -> bool:
        if depth > _DEPTH:
            return False
        found = self._callee(call, file)
        if found is None:
            return False
        callee_file, declaration = found
        key = (str(callee_file.path), declaration.start_byte)
        if key in visiting:
            return False
        if key not in self._bodies:
            self._bodies[key] = self._reads_only(callee_file, declaration, depth, visiting | {key})
        return self._bodies[key]

    def _callee(self, call: Node, file: go_scope.File) -> tuple[go_scope.File, Node] | None:
        """The one declaration ``call`` runs, and its file."""
        packages = self.packages
        assert packages is not None
        function = call.child_by_field_name("function")
        if function is None or call.child_by_field_name("type_arguments") is not None:
            return None
        if function.type == "identifier":
            name = _text(function)
            if file.clause is None or go_scope.local_binding(function, name) is not None:
                return None
            return self._function(file.directory, file.clause, name)
        if function.type != "selector_expression":
            return None
        operand = function.child_by_field_name("operand")
        field = function.child_by_field_name("field")
        if operand is None or field is None or field.type != "field_identifier":
            return None
        if operand.type == "identifier" and go_scope.local_binding(operand, _text(operand)) is None:
            imported = packages.imported(file, _text(operand))
            if imported is not None:
                return self._function(imported.directory, imported.clause, _text(field))
        owner = packages.static_type(operand, file)
        if owner is None or not packages.is_struct(owner):
            return None
        found = self._method(owner, _text(field))
        if found is None:
            return None
        receiver = go_scope._method_receiver_type(found[1])
        written = None
        parameters = found[1].child_by_field_name("receiver")
        for parameter in [] if parameters is None else parameters.named_children:
            if parameter.type == "parameter_declaration":
                written = parameter.child_by_field_name("type")
        # A value receiver reached through a pointer copies `*p`: a nil `p` panics
        # at the call. Only an operand proven not a pointer is enough.
        if receiver is None or written is None or (written.type != "pointer_type" and not self._not_pointer(operand, file)):
            return None
        return found

    def _not_pointer(self, operand: Node, file: go_scope.File) -> bool:
        """``operand`` is provably not a pointer: declared with a type that is none
        (:meth:`_named_not_pointer`), bound to a composite literal (not its address),
        or a field whose written type is none (an embedded ``*T`` is one)."""
        packages = self.packages
        assert packages is not None
        if operand.type == "identifier":
            name = _text(operand)
            binding = go_scope.local_binding(operand, name)
            where = file
            if binding is None and file.clause is not None:
                found = packages.package_var_binding(file.directory, file.clause, name)
                if found is not None:
                    where, binding = found
            if binding is None:
                return False
            if binding.type is not None:
                return self._named_not_pointer(binding.type, where, 0)
            return binding.value is not None and binding.value.type == "composite_literal"
        if operand.type == "selector_expression":
            inner, field = operand.child_by_field_name("operand"), operand.child_by_field_name("field")
            owner = None if inner is None else packages.static_type(inner, file)
            written = None if owner is None or field is None else packages.field_written(owner, _text(field))
            return written is not None and not _written_pointer(written[1]) and self._named_not_pointer(written[1], written[0], 0)
        return False

    def _named_not_pointer(self, written: Node, file: go_scope.File, depth: int) -> bool:
        """The written type ``written`` is not a pointer: a predeclared basic type, or a
        type the checkout declares once (an alias or a defined type) whose own written
        type is not a pointer, followed through named types."""
        packages = self.packages
        assert packages is not None
        if depth > 4 or written.type not in ("type_identifier", "qualified_type"):
            return False
        if written.type == "type_identifier" and _text(written) in _BASIC:
            return True
        ref = packages.resolve_type(written, file)
        if ref is None:
            return False
        specs = [
            (where, spec)
            for where in packages.package(ref.directory, ref.clause)
            for declaration in where.root.named_children
            if declaration.type == "type_declaration"
            for spec in declaration.named_children
            if spec.type in ("type_spec", "type_alias")
            and (n := spec.child_by_field_name("name")) is not None and _text(n) == ref.name
        ]
        if len(specs) != 1:
            return False
        where, spec = specs[0]
        body = spec.child_by_field_name("type")
        if body is None or spec.child_by_field_name("type_parameters") is not None:
            return False
        if body.type in ("struct_type", "interface_type", "map_type", "slice_type", "array_type", "channel_type", "function_type"):
            return True
        return self._named_not_pointer(body, where, depth + 1)

    def _declarations(self, directory: Path, clause: str) -> list[tuple[go_scope.File, Node]]:
        packages = self.packages
        assert packages is not None
        return [
            (file, declaration)
            for file in packages.package(directory, clause)
            for declaration in file.root.named_children
        ]

    def _function(self, directory: Path, clause: str, name: str) -> tuple[go_scope.File, Node] | None:
        """The package's one function ``name``; nothing else may be declared by it."""
        hits = []
        for file, declaration in self._declarations(directory, clause):
            if declaration.type == "function_declaration":
                found = declaration.child_by_field_name("name")
                if found is not None and _text(found) == name:
                    hits.append((file, declaration))
            elif declaration.type in ("var_declaration", "const_declaration", "type_declaration"):
                if any(_text(n) == name for n, _ in go_scope._statement_sites(declaration)):
                    return None
        return hits[0] if len(hits) == 1 else None

    def _method(self, owner: go_scope.TypeRef, name: str) -> tuple[go_scope.File, Node] | None:
        """The one method ``name`` declared on ``owner`` or ``*owner``."""
        hits = []
        for file, declaration in self._declarations(owner.directory, owner.clause):
            if declaration.type != "method_declaration":
                continue
            found = declaration.child_by_field_name("name")
            receiver = go_scope._method_receiver_type(declaration)
            if found is not None and _text(found) == name and receiver is not None and _text(receiver) == owner.name:
                hits.append((file, declaration))
        return hits[0] if len(hits) == 1 else None

    def _reads_only(
        self, file: go_scope.File, declaration: Node, depth: int, visiting: frozenset[tuple[str, int]]
    ) -> bool:
        """Whether the body of ``declaration`` is on the closed allowlist (see the
        module docstring)."""
        body = declaration.child_by_field_name("body")
        if body is None or declaration.child_by_field_name("type_parameters") is not None:
            return False

        def reads(node: Node) -> bool:
            return self._expression(node, file, depth, visiting)

        stack = [body]
        while stack:
            statement = stack.pop()
            if statement.type not in _STATEMENTS:
                return False
            if statement.type == "if_statement":
                if statement.child_by_field_name("initializer") is not None:
                    return False
                condition = statement.child_by_field_name("condition")
                if condition is None or not reads(condition):
                    return False
                stack.extend(
                    n for n in (statement.child_by_field_name("consequence"), statement.child_by_field_name("alternative"))
                    if n is not None
                )
            elif statement.type == "expression_switch_statement":
                if statement.child_by_field_name("initializer") is not None:
                    return False
                value = statement.child_by_field_name("value")
                if value is not None and not (reads(value) and self._basic(value, file)):
                    return False
                for case in (c for c in statement.named_children if c.type == "expression_case"):
                    values = case.child_by_field_name("value")
                    for item in [] if values is None else [v for v in values.named_children if v.type != "comment"]:
                        # A tagged switch compares each case with the tag.
                        if not reads(item) or (value is not None and not self._basic(item, file)):
                            return False
                stack.extend(c for c in statement.named_children if c.type in ("expression_case", "default_case"))
            elif statement.type == "expression_case":
                values = statement.child_by_field_name("value")
                stack.extend(c for c in statement.named_children if c.id != (values.id if values is not None else -1))
            elif statement.type == "return_statement":
                if not all(reads(c) for c in statement.named_children if c.type != "comment"):
                    return False
            elif statement.type in ("block", "statement_list", "default_case"):
                stack.extend(statement.named_children)
        return True

    # -- the expressions a pure body may hold: a closed allowlist ------------------------

    def _expression(self, node: Node, file: go_scope.File, depth: int, visiting: frozenset[tuple[str, int]]) -> bool:
        """Whether ``node`` is built only from what cannot panic or do work."""
        packages = self.packages
        assert packages is not None
        kind = node.type
        if kind in _LITERALS:
            return True
        if kind == "expression_list":
            return all(self._expression(c, file, depth, visiting) for c in node.named_children if c.type != "comment")
        if kind == "parenthesized_expression":
            inner = [c for c in node.named_children if c.type != "comment"]
            return len(inner) == 1 and self._expression(inner[0], file, depth, visiting)
        if kind == "identifier":
            return self._name(node, file)
        if kind == "selector_expression":
            return self._selector(node, file, depth, visiting)
        if kind == "unary_expression":
            operator = node.child_by_field_name("operator")
            operand = node.child_by_field_name("operand")
            if operator is None or operand is None:
                return False
            if _text(operator) == "!":
                return self._expression(operand, file, depth, visiting)
            # `&T{…}`: the address of a fresh composite literal.
            return _text(operator) == "&" and operand.type == "composite_literal" and self._expression(
                operand, file, depth, visiting
            )
        if kind == "binary_expression":
            return self._binary(node, file, depth, visiting)
        if kind == "composite_literal":
            return self._composite(node, file, depth, visiting)
        if kind == "call_expression":
            return self._allowed_call(node, file, depth, visiting)
        if kind == "index_expression":
            return self._map_read(node, file, depth, visiting)
        return False

    def _map_read(self, node: Node, file: go_scope.File, depth: int, visiting: frozenset[tuple[str, int]]) -> bool:
        """``m[k]`` with ``m`` proven a map by its declaration (a parameter, or a field
        of the struct its operand is declared with) whose key type is proven basic:
        reading a map never panics, a nil one included, and hashing a basic key
        neither."""
        packages = self.packages
        assert packages is not None
        operand, index = node.child_by_field_name("operand"), node.child_by_field_name("index")
        if operand is None or index is None or not self._expression(operand, file, depth, visiting):
            return False
        if not self._expression(index, file, depth, visiting):
            return False
        written: tuple[go_scope.File, Node] | None = None
        if operand.type == "identifier":
            binding = go_scope.local_binding(operand, _text(operand))
            if binding is not None and binding.type is not None:
                written = (file, binding.type)
        elif operand.type == "selector_expression":
            inner, field = operand.child_by_field_name("operand"), operand.child_by_field_name("field")
            owner = None if inner is None else packages.static_type(inner, file)
            found = None if owner is None or field is None else packages.field_written(owner, _text(field))
            written = None if found is None else (found[0], found[1])
        if written is None or written[1].type != "map_type":
            return False
        key = written[1].child_by_field_name("key")
        return key is not None and self._basic_type(key, written[0])

    def _name(self, node: Node, file: go_scope.File) -> bool:
        """A parameter, the receiver or a named result (the body binds nothing else),
        or a package-level ``var``/``const``/function of the callee's package: reading
        one can neither panic nor do work."""
        packages = self.packages
        assert packages is not None
        name = _text(node)
        if go_scope.local_binding(node, name) is not None:
            return True
        return file.clause is not None and packages.declares(file.directory, file.clause, name)

    def _selector(self, node: Node, file: go_scope.File, depth: int, visiting: frozenset[tuple[str, int]]) -> bool:
        """``pkg.Name`` (a package-level name of an import, never called here), or
        ``x.F`` with ``F`` a field the struct ``x`` is declared with declares, and
        ``x`` provably not a pointer (:meth:`_not_pointer`) or provably not nil there
        (:func:`_nil_guarded`): a field read through a pointer panics when it is nil,
        whether the pointer is a receiver, a parameter, a variable or an embedded
        ``*T`` field named explicitly. Never a method value, which panics through a nil
        pointer when bound."""
        packages = self.packages
        assert packages is not None
        operand, field = node.child_by_field_name("operand"), node.child_by_field_name("field")
        if operand is None or field is None or field.type != "field_identifier":
            return False
        if operand.type == "identifier" and go_scope.local_binding(operand, _text(operand)) is None:
            if packages.imported(file, _text(operand)) is not None:
                return True
            if any(_text(operand) == _import_name(spec) for spec in go_scope.import_specs(file.root)):
                return True
        if not self._expression(operand, file, depth, visiting):
            return False
        if not self._not_pointer(operand, file) and not _nil_guarded(operand, lambda n: self._builtin(n, file)):
            return False
        owner = packages.static_type(operand, file)
        return owner is not None and packages.field_written(owner, _text(field)) is not None

    def _binary(self, node: Node, file: go_scope.File, depth: int, visiting: frozenset[tuple[str, int]]) -> bool:
        operator = node.child_by_field_name("operator")
        left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
        if operator is None or left is None or right is None:
            return False
        if not (self._expression(left, file, depth, visiting) and self._expression(right, file, depth, visiting)):
            return False
        op = _text(operator)
        if op in ("&&", "||", "+", "-", "*"):
            # Go defines `+`, `-` and `*` on numbers and strings only; none panics.
            return True
        if op in ("==", "!=", "<", "<=", ">", ">="):
            # A comparison panics only on an interface holding an uncomparable value:
            # never against `nil`, never between proven basic types.
            if op in ("==", "!=") and (left.type == "nil" or right.type == "nil"):
                return True
            return self._basic(left, file) and self._basic(right, file)
        return False

    def _composite(self, node: Node, file: go_scope.File, depth: int, visiting: frozenset[tuple[str, int]]) -> bool:
        """``T{…}`` of a struct of the checkout, or a slice literal, over allowed values
        (a map literal can panic on a key; an array literal is left out with it)."""
        packages = self.packages
        assert packages is not None
        written = node.child_by_field_name("type")
        body = node.child_by_field_name("body")
        if written is None or body is None:
            return False
        if written.type == "slice_type":
            struct = False
        else:
            owner = packages.resolve_type(written, file)
            if owner is None or not packages.is_struct(owner):
                return False
            struct = True
        for element in (c for c in body.named_children if c.type != "comment"):
            if element.type == "keyed_element":
                parts = [c for c in element.named_children if c.type != "comment"]
                if not struct or len(parts) != 2:
                    return False
                value = parts[1]
            else:
                value = element
            if value.type == "literal_element":
                inner = [c for c in value.named_children if c.type != "comment"]
                if len(inner) != 1:
                    return False
                value = inner[0]
            if not self._expression(value, file, depth, visiting):
                return False
        return True

    def _allowed_call(self, call: Node, file: go_scope.File, depth: int, visiting: frozenset[tuple[str, int]]) -> bool:
        """``len(x)``, a conversion to a basic type, or a call of another proven-pure
        function; its arguments allowed too."""
        packages = self.packages
        assert packages is not None
        function = call.child_by_field_name("function")
        arguments = call.child_by_field_name("arguments")
        if function is None or arguments is None:
            return False
        args = [a for a in arguments.named_children if a.type != "comment"]
        if any(a.type == "variadic_argument" for a in args) or not all(
            self._expression(a, file, depth, visiting) for a in args
        ):
            return False
        if function.type == "identifier" and self._builtin(function, file):
            name = _text(function)
            if name == "len":
                return len(args) == 1
            return name in _BASIC and len(args) == 1 and self._basic(args[0], file)
        if function.type in ("type_identifier",) or function.type == "parenthesized_expression":
            return False
        return self._call(call, file, depth + 1, visiting)

    def _builtin(self, node: Node, file: go_scope.File) -> bool:
        """``node`` names Go's predeclared identifier of its spelling, not a local or a
        package-level declaration of the same name."""
        packages = self.packages
        assert packages is not None
        name = _text(node)
        return (
            go_scope.local_binding(node, name) is None
            and not go_scope.type_parameter(node, name)
            and (file.clause is None or not packages.declares(file.directory, file.clause, name))
        )

    def _basic(self, node: Node, file: go_scope.File, depth: int = 0) -> bool:
        """Whether ``node``'s static type is proven a basic type (string, number, bool)
        or a named type declared over one."""
        packages = self.packages
        assert packages is not None
        if depth > 6:
            return False
        kind = node.type
        if kind in ("interpreted_string_literal", "raw_string_literal", "int_literal", "float_literal",
                    "imaginary_literal", "rune_literal", "true", "false"):
            return True
        if kind == "parenthesized_expression":
            inner = [c for c in node.named_children if c.type != "comment"]
            return len(inner) == 1 and self._basic(inner[0], file, depth + 1)
        if kind == "unary_expression":
            operator, operand = node.child_by_field_name("operator"), node.child_by_field_name("operand")
            return operator is not None and _text(operator) == "!" and operand is not None and self._basic(
                operand, file, depth + 1
            )
        if kind == "binary_expression":
            left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
            return left is not None and right is not None and (
                self._basic(left, file, depth + 1) or self._basic(right, file, depth + 1)
            ) and _text(node.child_by_field_name("operator")) in ("+", "-", "*", "&&", "||", "==", "!=", "<", "<=", ">", ">=")
        if kind == "call_expression":
            function = node.child_by_field_name("function")
            return function is not None and function.type == "identifier" and self._builtin(function, file) and (
                _text(function) == "len" or _text(function) in _BASIC
            )
        if kind == "identifier":
            name = _text(node)
            binding = go_scope.local_binding(node, name)
            if binding is not None:
                return binding.type is not None and self._basic_type(binding.type, file, depth + 1)
            return file.clause is not None and self._package_name_basic(file.directory, file.clause, name, depth + 1)
        if kind == "selector_expression":
            operand, field = node.child_by_field_name("operand"), node.child_by_field_name("field")
            if operand is None or field is None or field.type != "field_identifier":
                return False
            if operand.type == "identifier" and go_scope.local_binding(operand, _text(operand)) is None:
                imported = packages.imported(file, _text(operand))
                if imported is not None:
                    return self._package_name_basic(imported.directory, imported.clause, _text(field), depth + 1)
            owner = packages.static_type(operand, file)
            written = None if owner is None else packages.field_written(owner, _text(field))
            return written is not None and self._basic_type(written[1], written[0], depth + 1)
        return False

    def _package_name_basic(self, directory: Path, clause: str, name: str, depth: int) -> bool:
        """A package-level ``var``/``const`` declared once with a basic type, or an
        untyped constant of a literal."""
        packages = self.packages
        assert packages is not None
        sites = [
            (f, spec)
            for f in packages.package(directory, clause)
            for declaration in f.root.named_children
            if declaration.type in ("var_declaration", "const_declaration")
            for spec in _walk(declaration)
            if spec.type in ("var_spec", "const_spec") and any(_text(n) == name for n in spec.children_by_field_name("name"))
        ]
        if len(sites) != 1:
            return False
        f, spec = sites[0]
        written = spec.child_by_field_name("type")
        if written is not None:
            return self._basic_type(written, f, depth + 1)
        value = spec.child_by_field_name("value")
        items = [] if value is None else [c for c in value.named_children if c.type != "comment"]
        names = spec.children_by_field_name("name")
        return spec.type == "const_spec" and len(items) == len(names) and all(
            i.type in ("interpreted_string_literal", "raw_string_literal", "int_literal", "float_literal",
                       "rune_literal", "true", "false") for i in items
        )

    def _basic_type(self, written: Node, file: go_scope.File, depth: int = 0) -> bool:
        """A written type that is basic, or names a type declared over a basic one."""
        packages = self.packages
        assert packages is not None
        if depth > 6:
            return False
        if written.type == "type_identifier" and _text(written) in _BASIC and self._builtin(written, file):
            return True
        if written.type not in ("type_identifier", "qualified_type"):
            return False
        owner = packages.resolve_type(written, file)
        if owner is None:
            return False
        specs = [
            (f, spec)
            for f in packages.package(owner.directory, owner.clause)
            for declaration in f.root.named_children
            if declaration.type == "type_declaration"
            for spec in declaration.named_children
            if spec.type in ("type_spec", "type_alias")
            and (n := spec.child_by_field_name("name")) is not None and _text(n) == owner.name
        ]
        if len(specs) != 1 or specs[0][1].child_by_field_name("type_parameters") is not None:
            return False
        f, spec = specs[0]
        underlying = spec.child_by_field_name("type")
        return underlying is not None and self._basic_type(underlying, f, depth + 1)


def _walk(node: Node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(current.children)


def _statements(block: Node) -> list[Node]:
    """A block's statements, comments dropped."""
    found: list[Node] = []
    for child in block.named_children:
        if child.type == "statement_list":
            found += [c for c in child.named_children if c.type != "comment"]
        elif child.type != "comment":
            found.append(child)
    return found


def _nil_guarded(operand: Node, builtin: Callable[[Node], bool]) -> bool:
    """``operand`` names a receiver or parameter ``p`` that cannot be nil where it is
    read: the function's first statement is ``if p == nil { return … }`` (or
    ``nil == p``, ``nil`` the predeclared one by ``builtin``, not a parameter or
    declaration of that name) holding that one ``return``, the read comes after it, outside any
    function literal, and nothing in the function can change ``p``: it is never
    assigned, redeclared, ranged over, shadowed or addressed (``&p``), and the function
    has no ``goto``."""
    if operand.type != "identifier":
        return False
    name = _text(operand)
    function = operand.parent
    while function is not None and function.type not in ("function_declaration", "method_declaration"):
        if function.type == "func_literal":
            return False
        function = function.parent
    if function is None:
        return False
    declared = [
        n
        for field in ("receiver", "parameters")
        if (holder := function.child_by_field_name(field)) is not None
        for parameter in holder.named_children
        if parameter.type in ("parameter_declaration", "variadic_parameter_declaration")
        for n in parameter.children_by_field_name("name")
        if n.type == "identifier" and _text(n) == name
    ]
    body = function.child_by_field_name("body")
    if len(declared) != 1 or body is None:
        return False
    statements = _statements(body)
    guard = statements[0] if statements else None
    if guard is None or guard.type != "if_statement" or operand.start_byte < guard.end_byte:
        return False
    if guard.child_by_field_name("initializer") is not None or guard.child_by_field_name("alternative") is not None:
        return False
    condition, consequence = guard.child_by_field_name("condition"), guard.child_by_field_name("consequence")
    if condition is None or consequence is None or condition.type != "binary_expression":
        return False
    operator = condition.child_by_field_name("operator")
    operands = [c for c in (condition.child_by_field_name("left"), condition.child_by_field_name("right")) if c is not None]
    sides = {(c.type, _text(c)) for c in operands}
    if operator is None or _text(operator) != "==" or sides != {("identifier", name), ("nil", "nil")}:
        return False
    if not all(builtin(c) for c in operands if c.type == "nil"):
        return False
    inside = _statements(consequence)
    if len(inside) != 1 or inside[0].type != "return_statement":
        return False
    for node in _walk(body):
        kind = node.type
        if kind == "goto_statement":
            return False
        if kind == "unary_expression":
            op, target = node.child_by_field_name("operator"), node.child_by_field_name("operand")
            if op is not None and _text(op) == "&" and target is not None and target.type == "identifier" and _text(target) == name:
                return False
        if kind in ("assignment_statement", "short_var_declaration", "range_clause"):
            left = node.child_by_field_name("left")
            if left is not None and any(t.type == "identifier" and _text(t) == name for t in _walk(left)):
                return False
        if kind in ("inc_statement", "dec_statement"):
            if any(t.type == "identifier" and _text(t) == name for t in node.named_children):
                return False
        if kind in ("var_spec", "const_spec", "parameter_declaration", "variadic_parameter_declaration", "type_switch_statement"):
            names = node.children_by_field_name("name") if kind != "type_switch_statement" else node.children_by_field_name("alias")
            if any(t.type == "identifier" and _text(t) == name for n in names for t in _walk(n)):
                return False
    return True


def _written_pointer(written: Node) -> bool:
    """A field's written type is a pointer: ``*T``, or an embedded ``*T`` (whose ``*``
    the grammar puts beside the type, not around it)."""
    if written.type == "pointer_type":
        return True
    holder = written.parent
    return holder is not None and holder.type == "field_declaration" and any(c.type == "*" for c in holder.children)


def _import_name(spec: Node) -> str | None:
    """The name an import spec binds: its alias, or its path's last element."""
    alias = spec.child_by_field_name("name")
    target = spec.child_by_field_name("path")
    if alias is not None:
        return _text(alias)
    return None if target is None else _text(target).strip('"`').rsplit("/", 1)[-1]
