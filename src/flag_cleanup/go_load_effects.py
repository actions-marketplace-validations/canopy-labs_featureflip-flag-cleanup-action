"""Go: keep the load of a checkout package whose import a fold stranded.

Go runs every imported package's ``init`` functions and package-level ``var``
initializers before ``main``, whether or not the importer uses a name of it. A fold
that drops the last use of an import (``lib.Value`` inside a folded read) leaves the
import unused, and the passes that delete unused imports take it: the program no
longer loads the package, and what its load did (``init`` printing, registering a
driver, a ``var x = setup()``) silently stops. ``go build``, ``go vet`` and
``gofmt`` stay green.

So an import the run deleted from a file comes back as a blank import,
``_ "path"``, put where the deleted one stood, when deleting it may stop work. A
package loads once per program, so what deleting the import can stop is the load of
each package of the checkout in the path's closure (the package it names and those
it imports, transitively) that does work, and that the file's package, as the run
leaves it, no longer reaches. A package does work when a non-test file of it that
some build compiles (``//go:build ignore`` and contradictory constraints are no
build) has an ``init`` function, a package-level ``var`` initializer not proven
inert (a closed list of literals, names and composites; a call, a conversion, an
index or a selector on anything but a package qualifier or the package's own
constant or type is work), or a blank or dot import of a package
outside the checkout. Anything it still
reaches still loads, and still before it. So the import stays deleted when

* another file of the package still imports the path (for a test file, any file of
  its directory, since they share the test binary);
* the path names no package of the checkout (one outside it is left as it was: its
  load is not this tool's to judge); or
* every package of the path's closure that does work is still reached through the
  package's other imports. Reaching counts only files every build compiles (no
  build constraint in the name or the text, no cgo) and follows only an import
  that names exactly one package of the checkout; the closure counts every file
  and every package an import may name.

An import of a path this reader cannot resolve is kept, blank, as if it named one.

A dot import (``. "path"``) is not deleted by the passes before this one, so one the
run left naming none of its package's exported names would not compile: it is
deleted here, or made blank when deleting it may stop work, by the same rule. One
of a package outside the checkout is left as it was. A name counts only in a use
position (not a declaration, not a struct literal's field key) that no declaration
in scope shadows (:func:`_dot_use`); a key of a literal whose type this reader
cannot resolve refuses the run instead.

Files the go command never builds (a name starting with ``_`` or ``.``) count
nowhere; a package under ``testdata/`` reaches nothing.

What this does not see: an import of a package outside the checkout by name (not
blank) is load-free here, so a third-party package whose own ``init`` registers
something is not kept for that.
Each kept import is reported as a ``bare import`` row, like the TypeScript pass that
keeps a module's load.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from tree_sitter import Node

from flag_cleanup import go_module, source_index, syntax

#: The ``bindings`` row kind: shared with the TypeScript pass, rendered as one callout.
KEPT = "bare import"


def _parse(text: str) -> Node:
    return syntax._parse(text, "go")


def _text(node: Node) -> str:
    return node.text.decode("utf-8", "replace")


def _specs(root: Node) -> list[Node]:
    found: list[Node] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "import_spec":
            found.append(node)
            continue
        if node.type in ("source_file", "import_declaration", "import_spec_list"):
            stack.extend(reversed(node.named_children))
    return sorted(found, key=lambda n: n.start_byte)


def _path(spec: Node) -> str | None:
    target = spec.child_by_field_name("path")
    if target is None or target.type != "interpreted_string_literal":
        return None
    return _text(target)[1:-1]


def _blank(spec: Node) -> bool:
    name = spec.child_by_field_name("name")
    return name is not None and name.type in ("blank_identifier", "dot")


def _imports(text: str) -> set[str]:
    return {p for spec in _specs(_parse(text)) if (p := _path(spec)) is not None}


def restore(summaries, repo_dir: str, rewrite) -> tuple[list, tuple[tuple[str, str, str], ...], dict[str, str]]:
    """Put back, blank, each import of a checkout package with load-time effects that
    the run deleted from a file; ``(path, KEPT, line)`` for each (see the module
    docstring). The third item names each file whose dot import this reader cannot
    settle (:func:`_dot_use`): the run must refuse, never write output that might not
    compile."""
    stop = Path(source_index.checkout_root(repo_dir))
    current: dict[Path, str] = {}
    for s in summaries:
        if str(s.path).endswith(".go") and not _deleted(s):
            current[Path(s.path).resolve()] = s.content
    checker = _Effects(stop)
    rows: list[tuple[str, str, str]] = []
    doubts: dict[str, str] = {}
    result = []
    for s in summaries:
        path = Path(s.path).resolve()
        if path not in current or s.original_content == s.content:
            result.append(s)
            continue
        before = _parse(s.original_content)
        after = _parse(s.content)
        if before.has_error or after.has_error:
            result.append(s)
            continue
        text = s.content
        dotted = {p for spec in _specs(before) if _dot(spec) and (p := _path(spec)) is not None}
        for target in sorted(dotted):
            text, row, doubt = _settle_dot(checker, path, target, text, current, repo_dir)
            if row is not None:
                rows.append(row)
            if doubt is not None:
                doubts.setdefault(s.path, doubt)
        after = _parse(text)
        kept = {p for spec in _specs(after) if (p := _path(spec)) is not None}
        for spec in _specs(before):
            target = _path(spec)
            if target is None or target in kept or _blank(spec):
                continue
            if not checker.loses_work(path, target, current):
                continue
            placed = _insert(s.original_content, text, spec, target)
            if placed is None:
                continue
            text = placed
            kept.add(target)
            rows.append((os.path.relpath(path, repo_dir), KEPT, f'import _ "{target}"'))
        if text == s.content:
            result.append(s)
            continue
        Path(s.path).write_text(text, encoding="utf-8")
        current[path] = text
        result.append(rewrite(s.path, s.original_content, text))
    return result, tuple(rows), doubts


def _dot(spec: Node) -> bool:
    name = spec.child_by_field_name("name")
    return name is not None and name.type == "dot"


def _settle_dot(checker: "_Effects", path: Path, target: str, text: str, current: dict[Path, str], repo_dir: str):
    """``text`` with its dot import of ``target`` settled once the run left the file
    naming none of that package's exported names: deleted, or made blank when its
    load does work (:meth:`_Effects.loses_work`). A dot import of a package this
    reader cannot list (outside the checkout, or not one package) is left as it is.
    Returns the text, the row to report, if any, and why the run must refuse, if
    this reader cannot decide."""
    root = _parse(text)
    spec = next((s for s in _specs(root) if _dot(s) and _path(s) == target), None)
    if spec is None:
        return text, None, None
    found = checker._targets(path.parent, target)
    if not found or len(found) != 1:
        return text, None, None
    (package,) = found
    exported = checker.exported(package)
    if exported is None:
        return text, None, None
    used = _dot_use(root, exported, _type_kinds(path, root, current))
    if used is None:
        return text, None, (
            f'the run leaves `. "{target}"` where this reader cannot tell whether a name of '
            "that package is still used (a name in a position it does not classify, or a "
            "composite literal key of a type it cannot resolve), so the import may be left "
            "unused or deleted while still needed"
        )
    if used:
        return text, None, None
    data = text.encode("utf-8")
    without = _drop_spec(data, spec).decode("utf-8")
    saved = current[path]
    current[path] = without
    try:
        loses = checker.loses_work(path, target, current, fresh=True)
    finally:
        current[path] = saved
    relative = os.path.relpath(path, repo_dir)
    if loses:
        name = spec.child_by_field_name("name")
        blank = (data[: name.start_byte] + b"_" + data[name.end_byte :]).decode("utf-8")
        return blank, (relative, KEPT, f'import _ "{target}"'), None
    return without, (relative, "import", f'. "{target}"'), None


#: Nodes that open a scope a declaration inside them is confined to.
_BLOCKS = frozenset({"block", "expression_case", "default_case", "type_case", "communication_case", "source_file"})
#: Statements whose header declarations reach their whole statement.
_HEADERS = frozenset({"if_statement", "for_statement", "expression_switch_statement", "type_switch_statement"})
_FUNCTIONS = frozenset({"function_declaration", "method_declaration", "func_literal"})


def _type_kinds(path: Path, root: Node, current: dict[Path, str]) -> dict[str, str]:
    """:func:`_kinds_of` the files of ``path``'s package (same directory, same
    package clause)."""
    clause = go_module.package_clause(root)
    roots: list[Node] = []
    for file in sorted(path.parent.glob("*.go")):
        text = _read(file.resolve(), current)
        if text is None:
            continue
        other = root if file.resolve() == path else _parse(text)
        if go_module.package_clause(other) == clause:
            roots.append(other)
    return _kinds_of(roots)


def _kinds_of(roots: list[Node]) -> dict[str, str]:
    """``name -> "struct" | "expression"`` for each type the package (its files'
    ``roots``) declares at package level whose name it declares nowhere else: one
    declaring occurrence of that name in the whole package (:func:`_declares`), of
    any kind. A name declared twice (a local type or alias, a type parameter, a var,
    const, parameter, result or field name, a label, an import name, ...) means
    something else somewhere, so it is left out and a literal of it has keys this
    reader does not decide."""
    declared: dict[str, int] = {}
    kinds: dict[str, str] = {}
    for root in roots:
        for node in _walk(root):
            if node.child_count == 0 and _declares(node):
                declared[_text(node)] = declared.get(_text(node), 0) + 1
        for node in root.named_children:
            if node.type != "type_declaration":
                continue
            for spec in node.named_children:
                if spec.type != "type_spec" or spec.child_by_field_name("type_parameters") is not None:
                    continue
                name, body = spec.child_by_field_name("name"), spec.child_by_field_name("type")
                if name is None or body is None:
                    continue
                if body.type == "struct_type":
                    kinds[_text(name)] = "struct"
                elif body.type in ("map_type", "slice_type", "array_type"):
                    kinds[_text(name)] = "expression"
    return {name: kind for name, kind in kinds.items() if declared.get(name) == 1}


def _declares(node: Node) -> bool:
    """``node`` (a leaf) is the name a declaration declares: any construct's ``name``
    or ``label`` field (types, aliases, type parameters, vars, consts, parameters,
    results, fields, methods, functions, imports, labels), a binding
    :func:`_binding_scope` knows (``:=``, ``range``, a type switch alias), or a
    method receiver's type parameter."""
    parent = node.parent
    if parent is None:
        return False
    index = next(i for i, c in enumerate(parent.children) if c.id == node.id)
    if parent.field_name_for_child(index) in ("name", "label"):
        return True
    if node.type in ("identifier", "type_identifier") and _receiver_type_parameter(node) is not None:
        return True
    return node.type == "identifier" and _binding_scope(node) is not False


def _walk(node: Node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(current.children)


def _binding_scope(node: Node) -> tuple[Node, int] | None | bool:
    """Where the declaration ``node`` (an identifier) makes its name mean something
    else: ``(scope, from_byte)``; ``False`` when ``node`` is not a declaration;
    ``None`` when it is one whose scope this reader does not know."""
    parent = node.parent
    if parent is None:
        return False
    kind = parent.type
    if kind in ("var_spec", "const_spec") and any(n.id == node.id for n in parent.children_by_field_name("name")):
        declaration = parent.parent
        while declaration is not None and declaration.type not in ("var_declaration", "const_declaration"):
            declaration = declaration.parent
        return _enclosing(declaration, declaration.end_byte if declaration is not None else 0)
    if kind in ("type_spec", "type_alias") and (n := parent.child_by_field_name("name")) is not None and n.id == node.id:
        return _enclosing(parent, parent.start_byte)
    if kind in ("parameter_declaration", "variadic_parameter_declaration"):
        if not any(n.id == node.id for n in parent.children_by_field_name("name")):
            return False
        function = parent.parent.parent if parent.parent is not None else None
        if function is None or function.type not in _FUNCTIONS:
            return (parent, parent.end_byte)  # a function type's parameter names nothing
        body = function.child_by_field_name("body")
        return (function, function.start_byte) if body is None else (body, body.start_byte)
    if kind == "type_parameter_declaration":
        function = parent
        while function is not None and function.type not in ("function_declaration", "method_declaration", "type_spec"):
            function = function.parent
        return None if function is None else (function, function.start_byte)
    if (method := _receiver_type_parameter(node)) is not None:
        return (method, method.start_byte)
    if kind == "function_declaration" and (n := parent.child_by_field_name("name")) is not None and n.id == node.id:
        return (parent.parent, 0) if parent.parent is not None else None
    if kind == "expression_list" and parent.parent is not None:
        holder = parent.parent
        left = holder.child_by_field_name("left") or holder.child_by_field_name("alias")
        if left is None or left.id != parent.id:
            return False
        if holder.type == "short_var_declaration":
            header = holder.parent
            if header is not None and header.type == "for_clause":
                header = header.parent
            if header is not None and header.type in _HEADERS:
                return (header, holder.end_byte)
            return _enclosing(holder, holder.end_byte)
        if holder.type in ("range_clause", "receive_statement"):
            if not any(c.type == ":=" for c in holder.children):
                return False
            scope = holder.parent
            if scope is None:
                return None
            return (scope, holder.end_byte)
        if holder.type == "type_switch_statement":
            value = holder.child_by_field_name("value")
            return (holder, value.end_byte if value is not None else holder.end_byte)
    return False


def _receiver_type_parameter(node: Node) -> Node | None:
    """The method whose receiver ``node`` declares a type parameter of
    (``func (b *Box[T]) …``: ``T``, in scope through the whole method), else
    ``None``."""
    holder = node.parent
    if holder is not None and holder.type == "type_elem":
        holder = holder.parent
    if holder is None or holder.type != "type_arguments":
        return None
    generic = holder.parent
    if generic is None or generic.type != "generic_type":
        return None
    written = generic
    while written.parent is not None and written.parent.type in ("pointer_type", "parenthesized_type"):
        written = written.parent
    declaration = written.parent
    if declaration is None or declaration.type != "parameter_declaration":
        return None
    if (typed := declaration.child_by_field_name("type")) is None or typed.id != written.id:
        return None
    receivers = declaration.parent
    method = receivers.parent if receivers is not None else None
    if method is None or method.type != "method_declaration":
        return None
    receiver = method.child_by_field_name("receiver")
    return method if receiver is not None and receiver.id == receivers.id else None


def _enclosing(node: Node | None, start: int) -> tuple[Node, int] | None:
    scope = None if node is None else node.parent
    while scope is not None and scope.type not in _BLOCKS:
        scope = scope.parent
    return None if scope is None else (scope, 0 if scope.type == "source_file" else start)


#: Where an identifier or type name is a use of what it names: ``(parent kind,
#: field)``, ``None`` for a child the grammar gives no field. Closed: a name in a
#: position on neither this list nor the non-use list of :func:`_dot_position`
#: (a construct this reader was not written for) leaves the use undecided.
_USE_POSITIONS = frozenset({
    # expressions
    ("expression_list", None), ("argument_list", None), ("variadic_argument", None),
    ("parenthesized_expression", None),
    ("call_expression", "function"), ("binary_expression", "left"), ("binary_expression", "right"),
    ("unary_expression", "operand"), ("selector_expression", "operand"),
    ("index_expression", "operand"), ("index_expression", "index"),
    ("slice_expression", "operand"), ("slice_expression", "start"), ("slice_expression", "end"),
    ("slice_expression", "capacity"), ("type_assertion_expression", "operand"),
    ("type_assertion_expression", "type"), ("type_conversion_expression", "type"),
    ("type_conversion_expression", "operand"), ("type_instantiation_expression", "type"),
    ("type_instantiation_expression", None), ("composite_literal", "type"), ("literal_element", None),
    # statements
    ("expression_statement", None), ("inc_statement", None), ("dec_statement", None),
    ("send_statement", "channel"), ("send_statement", "value"), ("range_clause", "right"),
    ("if_statement", "condition"), ("for_statement", None), ("for_clause", "condition"),
    ("expression_switch_statement", "value"), ("type_switch_statement", "value"), ("type_case", "type"),
    # types
    ("pointer_type", None), ("parenthesized_type", None), ("slice_type", "element"),
    ("array_type", "length"), ("array_type", "element"), ("implicit_length_array_type", "element"),
    ("map_type", "key"), ("map_type", "value"), ("channel_type", "value"), ("function_type", "result"),
    ("generic_type", "type"), ("type_elem", None), ("negated_type", None), ("type_constraint", None),
    ("parameter_declaration", "type"), ("variadic_parameter_declaration", "type"),
    ("function_declaration", "result"), ("method_declaration", "result"), ("func_literal", "result"),
    ("method_elem", "result"), ("field_declaration", "type"), ("var_spec", "type"), ("const_spec", "type"),
    ("type_spec", "type"), ("type_alias", "type"),
})


def _dot_use(root: Node, exported: set[str], kinds: dict[str, str]) -> bool | None:
    """Whether the file still uses a name a dot import gives it: an identifier or type
    name spelling one of the package's ``exported`` names whose position
    :func:`_dot_position` calls a use, and that no declaration of the same name in
    scope shadows. ``None`` when this reader cannot decide (a position it calls
    undecided, a declaration whose scope it does not know) and no clear use settles
    it. ``kinds``: the package's own types declared once (:func:`_kinds_of`), for a
    composite literal's keys."""
    bindings: dict[str, list[tuple[Node, int]]] = {}
    uses: list[Node] = []
    undecided = False
    for node in _walk(root):
        if node.type not in ("identifier", "type_identifier"):
            continue
        name = _text(node)
        if name not in exported or any(a.type == "import_declaration" for a in _ancestors(node)):
            continue
        scope = _binding_scope(node)
        if scope is None:
            undecided = True
            continue
        if scope is not False:
            bindings.setdefault(name, []).append(scope)
            continue
        position = _dot_position(node, kinds)
        if position == "use":
            uses.append(node)
        elif position is None:
            undecided = True
    for use in uses:
        shadowed = any(
            scope.start_byte <= use.start_byte < scope.end_byte and use.start_byte >= start
            for scope, start in bindings.get(_text(use), ())
        )
        if not shadowed:
            return True
    return None if undecided else False


def _dot_position(node: Node, kinds: dict[str, str]) -> str | None:
    """``"use"``, ``"none"`` or ``None`` (undecided) for an identifier or type name
    that is not a declaration. Not a use: anything inside a ``qualified_type``
    (``dep.Thing`` names the other package's ``Thing``) and a struct literal's field
    key. (A selector's field, a method or label name and a package qualifier are
    other node kinds, never asked.) A use: a position on :data:`_USE_POSITIONS`.
    Anything else is undecided."""
    if any(a.type == "qualified_type" for a in _ancestors(node)):
        return "none"
    parent = node.parent
    if parent is None:
        return None
    if parent.type == "literal_element" and parent.parent is not None and parent.parent.type == "keyed_element":
        key = parent.parent.child_by_field_name("key")
        if key is not None and key.id == parent.id:
            kind = _key_kind(node, kinds)
            return None if kind is None else ("none" if kind == "field" else "use")
    index = next(i for i, c in enumerate(parent.children) if c.id == node.id)
    return "use" if (parent.type, parent.field_name_for_child(index)) in _USE_POSITIONS else None


def _ancestors(node: Node):
    parent = node.parent
    while parent is not None:
        yield parent
        parent = parent.parent


def _key_kind(node: Node, kinds: dict[str, str]) -> str | None:
    """``"field"`` when ``node`` is a struct literal's key, ``"use"`` when it is an
    expression (anything else, a map or slice key included), ``None`` when it is the
    key of a literal whose type cannot be resolved."""
    element = node.parent
    keyed = element.parent if element is not None else None
    if element is None or element.type != "literal_element" or keyed is None or keyed.type != "keyed_element":
        return "use"
    key = keyed.child_by_field_name("key")
    if key is None or key.id != element.id:
        return "use"
    body = keyed.parent
    literal = body.parent if body is not None else None
    if literal is None or literal.type != "composite_literal":
        return None  # an element whose type the outer literal elides
    written = literal.child_by_field_name("type")
    if written is None:
        return None
    if written.type == "struct_type":
        return "field"
    if written.type in ("map_type", "slice_type", "array_type", "implicit_length_array_type"):
        return "use"
    if written.type == "type_identifier":
        kind = kinds.get(_text(written))
        if kind == "struct":
            return "field"
        if kind == "expression":
            return "use"
    return None


def _drop_spec(data: bytes, spec: Node) -> bytes:
    """``data`` without ``spec``: its line, or, when it is its declaration's only spec,
    the whole declaration and one blank line next to it."""
    holder = spec.parent
    target = spec
    if holder is not None and holder.type == "import_spec_list":
        if len([c for c in holder.named_children if c.type == "import_spec"]) == 1:
            target = holder.parent
    else:
        target = holder
    start = data.rfind(b"\n", 0, target.start_byte) + 1
    end = data.find(b"\n", target.end_byte)
    end = len(data) if end < 0 else end + 1
    if target != spec:
        if data[end : end + 1] == b"\n" and (start < 2 or data[start - 2 : start] == b"\n\n"):
            end += 1
    return data[:start] + data[end:]


def _deleted(summary) -> bool:
    from flag_cleanup import file_deletion

    return file_deletion.deleted(summary)


def _ignored(name: str) -> bool:
    """A file the go command never compiles: its name starts with ``_`` or ``.``."""
    return name.startswith(("_", "."))


def _in_testdata(directory: Path, stop: Path) -> bool:
    """``directory`` lies in a ``testdata`` directory of the checkout, which the go
    command leaves out of every package pattern."""
    try:
        parts = directory.resolve().relative_to(stop.resolve()).parts
    except ValueError:
        return False
    return "testdata" in parts


def _always_built(name: str, text: str, root: Node) -> bool:
    """A file every build of its package compiles: not ignored (:func:`_ignored`), no
    GOOS/GOARCH in its name, no build constraint before its package clause, no cgo."""
    from flag_cleanup.go_handles import _GOARCH, _GOOS

    if _ignored(name):
        return False

    stem = name[: -len(".go")]
    if stem.endswith("_test"):
        stem = stem[: -len("_test")]
    parts = stem.split("_")[1:]
    if parts and (parts[-1] in _GOOS or parts[-1] in _GOARCH):
        return False
    head = text.split("\npackage ", 1)[0]
    if any(line.strip().startswith(("//go:build", "// +build")) for line in head.splitlines()):
        return False
    return "C" not in {p for spec in _specs(root) if (p := _path(spec)) is not None}


class _Effects:
    """What loading packages of the checkout does, memoized per run."""

    def __init__(self, stop: Path) -> None:
        self.stop = stop
        self._modules: dict[Path, go_module.Module | None] = {}
        self._own: dict[Path, tuple[bool, set[str]] | None] = {}
        self._built: dict[Path, set[str]] = {}
        self._reach: dict[tuple[Path, bool], set[Path]] = {}

    def loses_work(self, path: Path, target: str, current: dict[Path, str], fresh: bool = False) -> bool:
        """Deleting ``path``'s import of ``target`` may stop work (see the module
        docstring). ``fresh`` recomputes what the package reaches: an import is being
        taken away, so an earlier answer may count it."""
        test = path.name.endswith("_test.go")
        siblings = self._siblings(path, current)
        if any(target in imports for sibling, imports in siblings if sibling != path):
            return False
        if fresh:
            self._reach.pop((path.parent, test), None)
        found = self._targets(path.parent, target)
        if found is None:
            return True
        work = self._work(d for d in found if d.is_dir())
        if work is None:
            return True
        if not work:
            return False
        reached = self._reached(path.parent, test, siblings)
        if fresh:
            self._reach.pop((path.parent, test), None)
        return not work <= reached

    def exported(self, directory: Path) -> set[str] | None:
        """The exported package-level names of ``directory``'s package; ``None`` when a
        file of it cannot be read or parsed."""
        names: set[str] = set()
        for file in sorted(directory.glob("*.go")):
            if file.name.endswith("_test.go") or _ignored(file.name):
                continue
            text = _read(file, {})
            if text is None:
                return None
            root = _parse(text)
            if root.has_error:
                return None
            for node in root.named_children:
                if node.type in ("function_declaration", "method_declaration"):
                    if node.type == "function_declaration" and (name := node.child_by_field_name("name")) is not None:
                        names.add(_text(name))
                    continue
                stack = list(node.named_children)
                while stack:
                    child = stack.pop()
                    if child.type in ("var_spec", "const_spec", "type_spec", "type_alias"):
                        names |= {_text(n) for n in child.children_by_field_name("name")}
                    elif child.type in ("var_spec_list", "const_spec_list", "type_spec_list"):
                        stack.extend(child.named_children)
        return {n for n in names if n[:1].isupper()}

    def _siblings(self, path: Path, current: dict[Path, str]) -> list[tuple[Path, set[str]]]:
        """``(file, imports)`` for each file of ``path``'s package (its directory, for a
        test) as the run leaves it: ``path`` itself, and the others every build
        compiles."""
        test = path.name.endswith("_test.go")
        clause = go_module.package_clause(_parse(current[path]))
        found: list[tuple[Path, set[str]]] = []
        for sibling in sorted(path.parent.glob("*.go")):
            sibling = sibling.resolve()
            if not test and sibling.name.endswith("_test.go"):
                continue
            text = _read(sibling, current)
            if text is None:
                continue
            root = _parse(text)
            if root.has_error or (not test and go_module.package_clause(root) != clause):
                continue
            if sibling != path and (not _always_built(sibling.name, text, root) or _in_testdata(sibling.parent, self.stop)):
                continue
            found.append((sibling, {p for spec in _specs(root) if (p := _path(spec)) is not None}))
        return found

    def _reached(self, directory: Path, test: bool, siblings: list[tuple[Path, set[str]]]) -> set[Path]:
        """The packages of the checkout the package still loads. Memoized: within a
        run an entry can only be missing an import this pass put back, which makes
        the answer more cautious, never less."""
        key = (directory, test)
        if key in self._reach:
            return self._reach[key]
        reached: set[Path] = set()
        frontier = [(directory, p) for _file, imports in siblings for p in sorted(imports)]
        while frontier:
            importer, imported = frontier.pop()
            found = self._targets(importer, imported)
            if not found or len(found) != 1:
                continue  # outside the checkout, or not one package: not followed
            (package,) = found
            if package in reached or not package.is_dir():
                continue
            reached.add(package)
            frontier.extend((package, p) for p in sorted(self._built_imports(package)))
        self._reach[key] = reached
        return reached

    def _built_imports(self, directory: Path) -> set[str]:
        """What the files of ``directory`` every build compiles import, tests aside."""
        if directory not in self._built:
            found: set[str] = set()
            # A package under `testdata/` is not one the build follows here: what it
            # imports reaches nothing (the cautious answer).
            for file in [] if _in_testdata(directory, self.stop) else sorted(directory.glob("*.go")):
                if file.name.endswith("_test.go"):
                    continue
                text = _read(file, {})
                if text is None:
                    continue
                root = _parse(text)
                if root.has_error or not _always_built(file.name, text, root):
                    continue
                found |= {p for spec in _specs(root) if (p := _path(spec)) is not None}
            self._built[directory] = found
        return self._built[directory]

    def _work(self, start) -> set[Path] | None:
        """The packages of the closure of ``start`` whose load does work; ``None`` when
        one of it cannot be read or resolved."""
        work: set[Path] = set()
        seen: set[Path] = set()
        frontier = list(start)
        while frontier:
            directory = frontier.pop()
            if directory in seen:
                continue
            seen.add(directory)
            own = self._own_load(directory)
            if own is None:
                return None
            does_work, imports = own
            if does_work:
                work.add(directory)
            for target in sorted(imports):
                found = self._targets(directory, target)
                if found is None:
                    return None
                frontier.extend(d for d in found if d.is_dir())
        return work

    def _own_load(self, directory: Path) -> tuple[bool, set[str]] | None:
        """Whether loading ``directory``'s package may itself do work, and what its
        files import; ``None`` when one cannot be read or parsed. Only files some build
        compiles count (:func:`_ever_built`). Work is an ``init`` function, a
        package-level ``var`` initializer that is not proven inert
        (:func:`_inert`), or a blank or dot import of a package outside the checkout
        (its load is not this reader's to judge; one inside is followed instead)."""
        if directory in self._own:
            return self._own[directory]
        roots: list[Node] = []
        for file in sorted(directory.glob("*.go")):
            if file.name.endswith("_test.go") or _ignored(file.name):
                continue
            text = _read(file, {})
            if text is None:
                self._own[directory] = None
                return None
            root = _parse(text)
            if root.has_error:
                self._own[directory] = None
                return None
            if _ever_built(file.name, text):
                roots.append(root)
        declared, structs = _package_names(roots)
        does_work = False
        imports: set[str] = set()
        for root in roots:
            for node in root.named_children:
                if node.type == "function_declaration":
                    name = node.child_by_field_name("name")
                    if name is not None and _text(name) == "init":
                        does_work = True
                elif node.type == "var_declaration" and not _inert_declaration(node, declared | _qualifiers(root), structs):
                    does_work = True
            for spec in _specs(root):
                target = _path(spec)
                if target is None:
                    self._own[directory] = None
                    return None
                imports.add(target)
                if _blank(spec) and not self._targets(directory, target):
                    does_work = True
        result = (does_work, imports)
        self._own[directory] = result
        return result

    def _targets(self, directory: Path, target: str) -> set[Path] | None:
        if directory not in self._modules:
            self._modules[directory] = go_module.module_of(directory, self.stop)
        module = self._modules[directory]
        if module is None:
            return set()
        return go_module.may_read(target, module, self.stop)


def _read(file: Path, current: dict[Path, str]) -> str | None:
    if file in current:
        return current[file]
    try:
        return file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


_LITERALS = frozenset({
    "int_literal", "float_literal", "imaginary_literal", "rune_literal", "interpreted_string_literal",
    "raw_string_literal", "true", "false", "nil", "iota",
})
#: Binary operators that cannot panic whatever their (valid) operands are.
_SAFE_BINARY = frozenset({"+", "-", "*", "|", "&", "^", "&^", "&&", "||", "<", "<=", ">", ">="})


def _package_names(roots: list[Node]) -> tuple[set[str], set[str]]:
    """The package-level ``const`` and type names of a package's files, and its struct
    type names."""
    declared: set[str] = set()
    structs: set[str] = set()
    for root in roots:
        for node in root.named_children:
            if node.type == "const_declaration":
                for spec in _walk(node):
                    if spec.type == "const_spec":
                        declared |= {_text(n) for n in spec.children_by_field_name("name") if n.type == "identifier"}
            elif node.type == "type_declaration":
                for spec in node.named_children:
                    kind = spec.child_by_field_name("type")
                    name = spec.child_by_field_name("name")
                    if spec.type in ("type_spec", "type_alias") and name is not None:
                        declared.add(_text(name))
                    if spec.type == "type_spec" and name is not None and kind is not None and kind.type == "struct_type":
                        structs.add(_text(name))
    return declared, structs


def _qualifiers(root: Node) -> set[str]:
    """The names a file's imports give it: an alias, else the path's last element
    (a ``/vN`` element dropped). A blank or dot import gives none."""
    found: set[str] = set()
    for spec in _specs(root):
        name = spec.child_by_field_name("name")
        target = _path(spec)
        if name is not None:
            if name.type == "package_identifier":
                found.add(_text(name))
            continue
        if target is None:
            continue
        parts = target.split("/")
        if len(parts) > 1 and re.fullmatch(r"v[0-9]+", parts[-1]):
            parts = parts[:-1]
        found.add(parts[-1])
    return found


def _var_specs(node: Node) -> list[Node]:
    found: list[Node] = []
    for child in node.named_children:
        if child.type == "var_spec":
            found.append(child)
        elif child.type == "var_spec_list":
            found.extend(c for c in child.named_children if c.type == "var_spec")
    return found


def _inert_declaration(node: Node, allowed: set[str], structs: set[str]) -> bool:
    """Every initializer of a package-level ``var`` declaration is proven inert."""
    for spec in _var_specs(node):
        value = spec.child_by_field_name("value")
        if value is not None and not all(_inert(e, allowed, structs) for e in value.named_children):
            return False
    return True


def _inert(node: Node, allowed: set[str], structs: set[str]) -> bool:
    """``node``, evaluated at load, can do nothing and cannot panic. A closed list:
    literals, names, a package-qualified name, parentheses, ``+ - ! ^`` of one,
    ``&`` of a composite literal, a binary operator that cannot panic (``/ % << >> ==
    !=`` only between literals), a function literal (defined, not run), and a
    composite literal of such elements whose keys are literals or the fields of a
    struct. Anything else (a call or conversion, an index, a slice, a receive, a type
    assertion, a dereference, a selector on anything but a package qualifier or a
    constant or type the package declares) is work."""
    kind = node.type
    if kind in _LITERALS or kind == "identifier" or kind == "func_literal":
        return True
    if kind == "parenthesized_expression":
        return all(_inert(c, allowed, structs) for c in node.named_children)
    if kind == "selector_expression":
        operand = node.child_by_field_name("operand")
        # Only on a package qualifier, or a constant or type the package declares
        # itself: anything else may be a variable (one a dot import gives included),
        # and a method value of a nil pointer panics.
        return operand is not None and operand.type == "identifier" and _text(operand) in allowed
    if kind == "unary_expression":
        operator = node.child_by_field_name("operator")
        operand = node.child_by_field_name("operand")
        if operator is None or operand is None:
            return False
        if _text(operator) in ("+", "-", "!", "^"):
            return _inert(operand, allowed, structs)
        return _text(operator) == "&" and operand.type == "composite_literal" and _inert(operand, allowed, structs)
    if kind == "binary_expression":
        operator = node.child_by_field_name("operator")
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        if operator is None or left is None or right is None:
            return False
        if _text(operator) in _SAFE_BINARY:
            return _inert(left, allowed, structs) and _inert(right, allowed, structs)
        return left.type in _LITERALS and right.type in _LITERALS
    if kind == "composite_literal":
        kind_node = node.child_by_field_name("type")
        body = node.child_by_field_name("body")
        struct = kind_node is not None and (
            kind_node.type == "struct_type" or (kind_node.type == "type_identifier" and _text(kind_node) in structs)
        )
        return body is not None and _inert_elements(body, struct, allowed, structs)
    return False


def _inert_elements(body: Node, struct: bool, allowed: set[str], structs: set[str]) -> bool:
    for element in body.named_children:
        if element.type == "keyed_element":
            key = element.child_by_field_name("key")
            value = element.child_by_field_name("value")
            if key is None or value is None:
                return False
            inner = key.named_children[0] if key.type == "literal_element" and key.named_children else key
            if not (inner.type in _LITERALS or (struct and inner.type in ("identifier", "field_identifier"))):
                return False
            element = value
        if element.type == "literal_element":
            if not element.named_children:
                return False
            element = element.named_children[0]
        if element.type == "literal_value":
            if not _inert_elements(element, False, allowed, structs):
                return False
        elif not _inert(element, allowed, structs):
            return False
    return True


#: Tags a GOOS sets besides its own name.
_IMPLIED = {"android": "linux", "ios": "darwin", "illumos": "solaris"}


def _ever_built(name: str, text: str) -> bool:
    """Some build may compile the file: its name's GOOS/GOARCH and its build
    constraint (``//go:build``, else ``// +build`` lines) can be met together by one
    GOOS, one GOARCH and any other tags but ``ignore``. A constraint this reader cannot
    parse counts as met. An ignored file (:func:`_ignored`) is never built."""
    from flag_cleanup.go_handles import _GOARCH, _GOOS

    if _ignored(name):
        return False

    stem = name[: -len(".go")]
    if stem.endswith("_test"):
        stem = stem[: -len("_test")]
    parts = stem.split("_")[1:]
    goos = goarch = None
    if parts and parts[-1] in _GOARCH:
        goarch = parts[-1]
        if len(parts) > 1 and parts[-2] in _GOOS:
            goos = parts[-2]
    elif parts and parts[-1] in _GOOS:
        goos = parts[-1]
    head = text.split("\npackage ", 1)[0]
    lines = [line.strip() for line in head.splitlines()]
    expression = None
    for line in lines:
        if line.startswith("//go:build"):
            expression = _parse_constraint(line[len("//go:build"):])
            if expression is None:
                return True
            break
    else:
        plus = [line[len("// +build"):].split() for line in lines if line.startswith("// +build")]
        if plus:
            expression = ("and", [("or", [("and", [_tag(t) for t in term.split(",")]) for term in line]) for line in plus])
    tags = sorted(_tags(expression)) if expression is not None else []
    free = [t for t in tags if t not in _GOOS and t not in _GOARCH and t != "ignore"]
    if len(free) > 12:
        return True
    for os_name in ([goos] if goos else [*sorted(_GOOS), None]):
        for arch in ([goarch] if goarch else [*sorted(_GOARCH), None]):
            fixed = {t: False for t in tags}
            if os_name:
                fixed[os_name] = True
                if os_name in _IMPLIED:
                    fixed[_IMPLIED[os_name]] = True
            if arch:
                fixed[arch] = True
            for bits in range(1 << len(free)):
                values = dict(fixed)
                values.update({t: bool(bits >> i & 1) for i, t in enumerate(free)})
                if expression is None or _holds(expression, values):
                    return True
    return False


def _tag(word: str):
    return ("not", ("tag", word[1:])) if word.startswith("!") else ("tag", word)


def _tags(expression) -> set[str]:
    kind = expression[0]
    if kind == "tag":
        return {expression[1]}
    if kind == "not":
        return _tags(expression[1])
    return set().union(*(_tags(e) for e in expression[1])) if expression[1] else set()


def _holds(expression, values: dict[str, bool]) -> bool:
    kind = expression[0]
    if kind == "tag":
        return values.get(expression[1], False)
    if kind == "not":
        return not _holds(expression[1], values)
    if kind == "and":
        return all(_holds(e, values) for e in expression[1])
    return any(_holds(e, values) for e in expression[1])


def _parse_constraint(source: str):
    """A ``//go:build`` expression as nested tuples; ``None`` when it does not parse."""
    import re

    tokens = re.findall(r"\|\||&&|!|\(|\)|[\w.]+|\S", source)
    position = 0

    def peek():
        return tokens[position] if position < len(tokens) else None

    def take():
        nonlocal position
        position += 1
        return tokens[position - 1]

    def either():
        terms = [both()]
        while peek() == "||":
            take()
            terms.append(both())
        return terms[0] if len(terms) == 1 else ("or", terms)

    def both():
        terms = [single()]
        while peek() == "&&":
            take()
            terms.append(single())
        return terms[0] if len(terms) == 1 else ("and", terms)

    def single():
        token = peek()
        if token == "!":
            take()
            return ("not", single())
        if token == "(":
            take()
            inner = either()
            if take() != ")":
                raise ValueError
            return inner
        if token is None or not re.fullmatch(r"[\w.]+", token):
            raise ValueError
        return ("tag", take())

    try:
        result = either()
    except (ValueError, IndexError):
        return None
    return result if position == len(tokens) else None


def _insert(original: str, text: str, spec: Node, target: str) -> str | None:
    """``text`` with ``_ "target"`` put where ``spec`` stood in ``original``: beside
    the neighbour of its import group that is still there, or, with its whole
    declaration gone, as an ``import`` of its own after the package clause."""
    line = f'_ "{target}"'
    holder = spec.parent
    after = _parse(text)
    remaining = {p: s for s in _specs(after) if (p := _path(s)) is not None}
    if holder is not None and holder.type == "import_spec_list":
        group = _group(original, holder, spec)
        index = next(i for i, s in enumerate(group) if s.id == spec.id)
        for neighbour, place in [*((s, "after") for s in reversed(group[:index])), *((s, "before") for s in group[index + 1 :])]:
            name = _path(neighbour)
            found = remaining.get(name) if name is not None else None
            if found is None or found.parent is None or found.parent.type != "import_spec_list":
                continue
            return _beside(text, found, line, place)
        lists = [s.parent for s in remaining.values() if s.parent is not None and s.parent.type == "import_spec_list"]
        if lists:
            closing = lists[0].end_byte - 1
            data = text.encode("utf-8")
            indent = _indent(original, spec)
            insert = f"\n{indent}{line}\n".encode("utf-8")
            return (data[:closing].rstrip() + b"\n" + insert + data[closing:]).decode("utf-8")
    clause = next((c for c in after.named_children if c.type == "package_clause"), None)
    if clause is None:
        return None
    data = text.encode("utf-8")
    return (data[: clause.end_byte] + f"\n\nimport {line}".encode("utf-8") + data[clause.end_byte :]).decode("utf-8")


def _group(source: str, holder: Node, spec: Node) -> list[Node]:
    """The specs of ``spec``'s run in ``holder``: the ones with no blank line between."""
    specs = [c for c in holder.named_children if c.type == "import_spec"]
    groups: list[list[Node]] = [[]]
    previous: Node | None = None
    data = source.encode("utf-8")
    for current in specs:
        if previous is not None and b"\n\n" in data[previous.end_byte : current.start_byte].replace(b"\r", b"").replace(b" ", b"").replace(b"\t", b""):
            groups.append([])
        groups[-1].append(current)
        previous = current
    return next(g for g in groups if any(s.id == spec.id for s in g))


def _indent(source: str, node: Node) -> str:
    data = source.encode("utf-8")
    start = data.rfind(b"\n", 0, node.start_byte) + 1
    return data[start : node.start_byte].decode("utf-8")


def _beside(text: str, neighbour: Node, line: str, place: str) -> str:
    data = text.encode("utf-8")
    indent = _indent(text, neighbour).encode("utf-8")
    if place == "after":
        end = data.find(b"\n", neighbour.end_byte)
        end = len(data) if end < 0 else end
        return (data[:end] + b"\n" + indent + line.encode("utf-8") + data[end:]).decode("utf-8")
    start = data.rfind(b"\n", 0, neighbour.start_byte) + 1
    return (data[:start] + indent + line.encode("utf-8") + b"\n" + data[start:]).decode("utf-8")
