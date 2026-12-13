"""Go: an accessor that reads an in-house flag registry by the key.

    var catalog = map[string]Flag{"new-checkout": {Name: "new-checkout", Default: false}}
    var cache = map[string]map[string]bool{}  // tenant -> flag -> value, written by setters

    func IsEnabled(tenant, name string) bool {
        f, ok := catalog[name]
        if !ok {
            log.Warnf("unknown flag %q", name)
            return false
        }
        mu.RLock()
        overrides, has := cache[tenant]
        if has {
            if v, found := overrides[name]; found {
                mu.RUnlock()
                return v
            }
        }
        mu.RUnlock()
        return f.Default
    }

The registry is the flag store, as an SDK is: every value the accessor can return
is a lookup of the key in it. :func:`accepts` holds the whole body to that, and to
nothing else. Every ``return`` is one of:

* the value of a comma-ok index of the key, ``v, found := M[name]``, inside
  ``if found { … }``: ``M`` a package-level, unexported ``map[…]bool``, or a local
  bound to an index of a package-level, unexported ``map[…]map[…]bool`` by another
  parameter (a tenant's values): the store's values;
* a ``bool`` field of the registry entry, ``e.F`` after ``e, ok := R[name]``. The
  registry ``R`` is a package-level, unexported ``map[…]T`` of a struct type ``T``
  declaring ``F bool``, initialised by a literal and otherwise written only as
  ``R[<literal or package constant>] = T{…}`` (a registration of a literal entry):
  any other write, a ``delete``, a reassignment, its address or handing ``R`` on
  whole refuses;
* a ``true``/``false`` literal directly in ``if !ok { … }`` for the registry
  lookup's ``ok``: the store's answer for a key it does not hold. That branch may
  hold, before the ``return``, only calls as statements of a function of another,
  imported package (``log.Warnf``) whose arguments are literals or the key.

Beside those, only lock and unlock calls of a ``sync`` mutex (as statements or
deferred), paired on every path: each ``return`` is reached with every lock the
body took released (by then or by a ``defer``), never released twice, and a write
lock never taken twice; and ``if`` statements on one of the lookups' ``ok`` names.
No name the lookups bind is written again, no closure, no ``else``, no loop, no
other use of the key.

That much is the same for every key. For the flag being removed (:func:`accepts`'s
``flag_key``) two things more must hold, or the fold could change what production
answers:

* the registry's own literal holds the key (a string, or a constant of the
  registry's package that is the string). Then ``R[key]`` always finds it, since
  nothing deletes an entry: the ``!ok`` branch never runs for this flag, and its
  calls are never judged as loggers. A key only a test registers, or nothing
  does, refuses: production answers the ``!ok`` literal (or stops), and the fold
  would answer the flag's treatment instead;
* production code does not pin this flag in the store's values: no non-test
  function of the registry's package that writes a store spells the key, no
  store's own initialiser does, and no non-test call of such a writer sits in a
  declaration that spells the key (as a string or a constant holding it). A
  writer handed the key at run time (``Set(org, name, v)``) is the store's
  ordinary use, the way a flag is toggled in an SDK's dashboard.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tree_sitter import Node

from flag_cleanup import cross_file_keys
from flag_cleanup.go_scope import _imports, _specs, _text, local_binding


def accepts(profile, declaration, parameter: str, flag_key: str | None = None) -> bool | str:
    """``False`` when ``declaration``'s body is no registry read of its key ``parameter``
    (above), ``True`` when it is one for ``flag_key``, or why it is one that may not
    answer ``flag_key`` from the store."""
    body = declaration.body
    if body is None or body.type != "block":
        return False
    judge = _Judge(profile, declaration, parameter)
    if not (judge.block(body, None, _Locks()) and judge.returned and judge.registry is not None and judge.all_uses_seen()):
        return judge.why or False
    if flag_key is None:
        return "reads a flag registry, which is judged for one flag's key only"
    memo = profile.__dict__.setdefault("_go_registry_memo", {})
    key = (declaration.where, flag_key)
    if key not in memo:
        memo[key] = _for_flag(judge, flag_key)
    found = memo[key]
    return True if found is None else found


@dataclass
class _Locks:
    """The locks a path through the body holds, and what its ``defer``s will release."""

    held: dict = field(default_factory=dict)
    deferred: dict = field(default_factory=dict)

    def copy(self) -> "_Locks":
        return _Locks(dict(self.held), dict(self.deferred))

    def same(self, other: "_Locks") -> bool:
        def live(counts: dict) -> dict:
            return {k: v for k, v in counts.items() if v}

        return live(self.held) == live(other.held) and live(self.deferred) == live(other.deferred)

    def closed(self) -> bool:
        """Whether a ``return`` here leaves every lock as the call found it."""
        return all(self.held.get(k, 0) + self.deferred.get(k, 0) == 0 for k in {*self.held, *self.deferred})


class _Judge:
    def __init__(self, profile, declaration, parameter: str) -> None:
        self.profile = profile
        self.declaration = declaration
        self.key = parameter
        self.file = declaration.context[0]
        #: value name -> "store" (a comma-ok value of the key) or "entry" (a registry entry)
        self.values: dict[str, str] = {}
        #: an ``ok`` name -> the value name its lookup bound
        self.oks: dict[str, str] = {}
        #: local names bound to a tenant's map of the store
        self.tenants: set[str] = set()
        #: the registry entries' struct field types: entry name -> {field: type}
        self.fields: dict[str, dict[str, str]] = {}
        self.bound: set[str] = set()
        self.uses: set[int] = set()
        self.returned = False
        #: ``(name, binding)`` of the registry the entries are looked up in
        self.registry: tuple[str, object] | None = None
        #: the package-level maps of the store's values
        self.stores: set[str] = set()
        #: why a registry read was refused, when it was one
        self.why: str | None = None

    # -- statements ---------------------------------------------------------------

    def block(self, block: Node, guarded: str | None, locks: _Locks) -> bool:
        return all(self.statement(s, guarded, locks) for s in _statements(block))

    def statement(self, node: Node, guarded: str | None, locks: _Locks) -> bool:
        if node.type == "short_var_declaration":
            return self.lookup(node)
        if node.type in ("expression_statement", "defer_statement"):
            call = node.named_children[0] if node.named_children else None
            if call is None or call.type != "call_expression" or not self.profile.lock(call, self.declaration):
                return False
            step = self.profile.lock_step(call, self.declaration)
            if step is None:
                return False
            lock, change = step
            if node.type == "defer_statement":
                locks.deferred[lock] = locks.deferred.get(lock, 0) + change
                return True
            locks.held[lock] = locks.held.get(lock, 0) + change
            if locks.held[lock] < 0:
                self.why = f"releases a lock it did not take (`{_text(call)[:60]}`), which panics"
                return False
            if locks.held[lock] > 1 and lock[1] == "w":
                self.why = f"takes a lock it already holds (`{_text(call)[:60]}`), which deadlocks"
                return False
            return True
        if node.type == "if_statement":
            return self.branch(node, locks)
        if node.type == "return_statement":
            return self.result(node, guarded) and self._closed(node, locks)
        return False

    def _closed(self, node: Node, locks: _Locks) -> bool:
        if locks.closed():
            return True
        self.why = f"returns (`{_text(node)[:60]}`) with a lock taken and not released, or released twice"
        return False

    def branch(self, node: Node, locks: _Locks) -> bool:
        if node.child_by_field_name("alternative") is not None:
            return False
        initializer = node.child_by_field_name("initializer")
        if initializer is not None and not self.lookup(initializer):
            return False
        condition = node.child_by_field_name("condition")
        consequence = node.child_by_field_name("consequence")
        if condition is None or consequence is None:
            return False
        inner = locks.copy()
        if condition.type == "identifier" and _text(condition) in self.oks:
            if not self.block(consequence, _text(condition), inner):
                return False
        elif (
            condition.type == "unary_expression"
            and _text(condition.child_by_field_name("operator")) == "!"
            and (operand := condition.child_by_field_name("operand")) is not None
            and operand.type == "identifier"
            and self.values.get(self.oks.get(_text(operand), "")) == "entry"
        ):
            # Only the registry lookup's own `!ok`: a key the registry does not hold.
            if not self.unknown_key(consequence, inner):
                return False
        else:
            return False
        statements = _statements(consequence)
        if statements and statements[-1].type == "return_statement":
            return True  # the path ended there; the one after the `if` holds what it held before
        if not inner.same(locks):
            self.why = "takes or releases a lock on one side of an `if` only"
            return False
        return True

    def unknown_key(self, consequence: Node, locks: _Locks) -> bool:
        """``if !ok { <reporting calls>; return <literal> }``."""
        statements = _statements(consequence)
        if not statements or statements[-1].type != "return_statement":
            return False
        values = self._returned(statements[-1])
        if values is None or values.type not in ("true", "false"):
            return False
        for statement in statements[:-1]:
            call = statement.named_children[0] if statement.type == "expression_statement" and statement.named_children else None
            if call is None or call.type != "call_expression" or not all(self._inert(a) for a in self.profile.arguments(call)):
                return False
            if not self._imported_function(call.child_by_field_name("function")):
                return False
        if not self._closed(statements[-1], locks):
            return False
        self.returned = True
        return True

    def _imported_function(self, function: Node | None) -> bool:
        """``pkg.F``, ``pkg`` an import of the file: a report through another package (a
        logger), never the registry's own package (which may write the store) nor a method."""
        if function is None or function.type != "selector_expression":
            return False
        operand = function.child_by_field_name("operand")
        if operand is None or operand.type != "identifier" or local_binding(operand, _text(operand)) is not None:
            return False
        if self.file.clause is not None and self.profile.packages.package_var_binding(self.file.directory, self.file.clause, _text(operand)) is not None:
            return False
        imported = self.profile.packages.imported(self.file, _text(operand))
        if imported is not None:
            return imported.directory.resolve() != self.file.directory.resolve()
        return _imports(self.file.root, _text(operand))

    def _inert(self, argument: Node) -> bool:
        if argument.type in ("interpreted_string_literal", "raw_string_literal", "int_literal", "true", "false", "nil"):
            return True
        if argument.type == "identifier" and _text(argument) == self.key:
            self.uses.add(argument.id)
            return True
        return False

    def lookup(self, node: Node) -> bool:
        """``a, b := X[y]``: a registry entry, a store value or a tenant's map."""
        if node.type != "short_var_declaration":
            return False
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        names = [c for c in left.named_children] if left is not None else []
        values = [c for c in right.named_children] if right is not None else []
        if len(names) != 2 or len(values) != 1 or any(n.type != "identifier" for n in names) or values[0].type != "index_expression":
            return False
        value, ok = _text(names[0]), _text(names[1])
        if {value, ok} & (self.bound | {self.key, "_"}) or value == ok:
            return False
        index = values[0]
        operand = index.child_by_field_name("operand")
        key = index.child_by_field_name("index")
        if operand is None or key is None or operand.type != "identifier":
            return False
        if key.type == "identifier" and _text(key) == self.key:
            kind = self._keyed(operand)
            if kind is None:
                return False
            self.uses.add(key.id)
            self.values[value] = kind[0]
            if kind[0] == "entry":
                self.fields[value] = kind[1]
        elif key.type == "identifier" and key.parent is not None and self._other_parameter(_text(key)) and self._tenant_store(operand):
            self.tenants.add(value)
            self.stores.add(_text(operand))
        else:
            return False
        self.oks[ok] = value
        self.bound |= {value, ok}
        return True

    def result(self, node: Node, guarded: str | None) -> bool:
        value = self._returned(node)
        if value is None:
            return False
        if value.type == "identifier" and self.values.get(_text(value)) == "store" and guarded is not None and self.oks.get(guarded) == _text(value):
            self.returned = True
            return True
        if value.type == "selector_expression":
            operand = value.child_by_field_name("operand")
            field_node = value.child_by_field_name("field")
            if (
                operand is not None
                and field_node is not None
                and operand.type == "identifier"
                and self.values.get(_text(operand)) == "entry"
                and self.fields.get(_text(operand), {}).get(_text(field_node)) == "bool"
            ):
                self.returned = True
                return True
        return False

    @staticmethod
    def _returned(node: Node) -> Node | None:
        items = [c for c in node.named_children if c.type != "comment"]
        if len(items) != 1:
            return None
        value = items[0]
        if value.type == "expression_list":
            inner = [c for c in value.named_children if c.type != "comment"]
            if len(inner) != 1:
                return None
            value = inner[0]
        return value

    # -- the maps -----------------------------------------------------------------

    def _package_var(self, operand: Node):
        name = _text(operand)
        if local_binding(operand, name) is not None or self.file.clause is None:
            return None
        return self.profile.packages.package_var_binding(self.file.directory, self.file.clause, name)

    def _keyed(self, operand: Node) -> tuple[str, dict[str, str]] | None:
        """``("store", {})`` for a map of the store indexed by the key, ``("entry",
        fields)`` for the registry, None for anything else."""
        name = _text(operand)
        if name in self.tenants:
            return "store", {}
        site = self._package_var(operand)
        if site is None or name[:1].isupper():
            return None  # an exported map any package may write
        file, binding = site
        kind = _map_type(binding)
        if kind is None:
            return None
        value = kind.child_by_field_name("value")
        if value is not None and _text(value) == "bool":
            self.stores.add(name)
            return "store", {}
        if value is None or value.type != "type_identifier":
            return None
        fields = self._struct_fields(_text(value))
        if fields is None or binding.value is None or binding.value.type != "composite_literal":
            return None
        if self.registry is not None and self.registry[0] != name:
            return None  # entries of two registries
        if not self._registrations_only(name, _text(value)):
            return None
        self.registry = (name, binding)
        return "entry", fields

    def _tenant_store(self, operand: Node) -> bool:
        """A package-level, unexported ``map[…]map[…]bool``: each tenant's values of the store."""
        site = self._package_var(operand)
        if site is None or _text(operand)[:1].isupper():
            return False
        kind = _map_type(site[1])
        value = kind.child_by_field_name("value") if kind is not None else None
        inner = value.child_by_field_name("value") if value is not None and value.type == "map_type" else None
        return inner is not None and _text(inner) == "bool"

    def _other_parameter(self, name: str) -> bool:
        return name != self.key and name in self.declaration.parameters

    def _struct_fields(self, type_name: str) -> dict[str, str] | None:
        found: dict[str, str] | None = None
        for file in self.profile.packages.package(self.file.directory, self.file.clause):
            for declaration in file.root.named_children:
                if declaration.type != "type_declaration":
                    continue
                for spec in _specs(declaration, "type_spec"):
                    named = spec.child_by_field_name("name")
                    body = spec.child_by_field_name("type")
                    if named is None or _text(named) != type_name:
                        continue
                    if found is not None or body is None or body.type != "struct_type":
                        return None
                    found = {}
                    for field_node in cross_file_keys.walk(body):
                        if field_node.type != "field_declaration":
                            continue
                        written = field_node.child_by_field_name("type")
                        for n in field_node.children_by_field_name("name"):
                            found[_text(n)] = _text(written) if written is not None else ""
        return found

    def _registrations_only(self, name: str, type_name: str) -> bool:
        """Every mention of the registry ``name`` in its package is its declaration, a read
        of an entry (``R[x]``, ``range R``, ``len(R)``), or ``R[<literal or constant>] = T{…}``
        as a statement."""
        constants = _package_constants(self.profile, self.file.directory, self.file.clause)
        for file in self.profile.packages.package(self.file.directory, self.file.clause):
            if file.root.has_error:
                return False
            for node in cross_file_keys.walk(file.root):
                if node.type != "identifier" or _text(node) != name:
                    continue
                if local_binding(node, name) is not None:
                    continue  # another name, local to its function
                parent = node.parent
                if parent is not None and parent.type == "var_spec" and any(n.id == node.id for n in parent.children_by_field_name("name")):
                    continue  # the declaration
                if parent is not None and parent.type == "index_expression" and parent.child_by_field_name("operand") == node:
                    holder = parent.parent
                    if holder is not None and holder.type == "expression_list" and holder.parent is not None and holder.parent.type == "assignment_statement" and holder.parent.child_by_field_name("left") == holder:
                        if not _literal_registration(holder.parent, parent, type_name, constants):
                            return False
                        continue
                    if holder is not None and holder.type in ("inc_statement", "dec_statement", "unary_expression") and not (
                        holder.type == "unary_expression" and _text(holder.child_by_field_name("operator")) != "&"
                    ):
                        return False
                    continue
                if parent is not None and parent.type == "range_clause" and parent.child_by_field_name("right") == node:
                    continue
                if parent is not None and parent.type == "argument_list":
                    call = parent.parent
                    function = call.child_by_field_name("function") if call is not None else None
                    if function is not None and function.type == "identifier" and _text(function) == "len":
                        continue
                return False
        return True

    def all_uses_seen(self) -> bool:
        """Every use of the key is one this judged (a lookup's index, a report's argument)."""
        uses = self.profile.uses(self.declaration, self.key)
        return all(u.id in self.uses for u in uses)


def _statements(block: Node) -> list[Node]:
    statements = [c for c in block.named_children if c.type != "comment"]
    inner = next((c for c in statements if c.type == "statement_list"), None)
    if inner is not None:
        statements = [c for c in inner.named_children if c.type != "comment"]
    return statements


def _map_type(binding) -> Node | None:
    written = binding.type
    if written is None and binding.value is not None and binding.value.type == "composite_literal":
        written = binding.value.child_by_field_name("type")
    return written if written is not None and written.type == "map_type" else None


def _literal_registration(assignment: Node, index: Node, type_name: str, constants: dict[str, str | None]) -> bool:
    """``R[<literal or package constant>] = T{…}``: one target, one value, ``=``."""
    left = assignment.child_by_field_name("left")
    right = assignment.child_by_field_name("right")
    operator = assignment.child_by_field_name("operator")
    if left is None or right is None or len(left.named_children) != 1 or len(right.named_children) != 1:
        return False
    if operator is not None and _text(operator) != "=":
        return False
    key = index.child_by_field_name("index")
    if key is None or key.type not in ("interpreted_string_literal", "raw_string_literal", "identifier"):
        return False
    if key.type == "identifier" and (local_binding(key, _text(key)) is not None or _text(key) not in constants):
        return False  # a local, a parameter or a package `var`: whatever runs before names it
    value = right.named_children[0]
    written = value.child_by_field_name("type") if value.type == "composite_literal" else None
    return written is not None and _text(written) == type_name


# -- the flag being removed ---------------------------------------------------------


def _package_constants(profile, directory, clause) -> dict[str, str | None]:
    """The package-level constants of a package: name -> the string it is, or None for any
    other value (a number, an expression, an ``iota``)."""
    found: dict[str, str | None] = {}
    if clause is None:
        return found
    for file in profile.packages.package(directory, clause):
        for declaration in file.root.named_children:
            if declaration.type != "const_declaration":
                continue
            for spec in _specs(declaration, "const_spec"):
                names = [n for n in spec.children_by_field_name("name") if n.type == "identifier"]
                value = spec.child_by_field_name("value")
                items = [c for c in value.named_children if c.type != "comment"] if value is not None else []
                for i, name in enumerate(names):
                    item = items[i] if len(items) == len(names) else None
                    # Declared twice (per build constraint): which one builds is not known here.
                    found[_text(name)] = None if _text(name) in found or item is None else _string(item)
    return found


def _string(node: Node) -> str | None:
    """The value of a string literal with no escapes, or None."""
    text = _text(node)
    if node.type == "raw_string_literal" and len(text) >= 2:
        return text[1:-1]
    if node.type == "interpreted_string_literal" and len(text) >= 2 and "\\" not in text:
        return text[1:-1]
    return None


def _for_flag(judge: _Judge, flag_key: str) -> str | None:
    """Why the registry read may not answer ``flag_key`` from the store, or None."""
    profile = judge.profile
    file = judge.file
    constants = _package_constants(profile, file.directory, file.clause)
    name, binding = judge.registry
    if not _literal_holds(binding.value, flag_key, constants):
        return (
            f"reads the flag registry `{name}`, whose literal does not hold `{flag_key}`: production answers "
            "it as a key the registry does not hold, which a fold would not keep"
        )
    repo_dir = profile.repo_dir
    linked = _linknamed(profile, repo_dir, file)
    if linked is not None:
        return (
            f"reads the flag registry `{name}`, whose package another file reaches past its exported "
            f"names (`//go:linkname` in {linked}), so its entries may change unseen"
        )
    spelled = _key_constants(profile, repo_dir, flag_key)
    package_files = [
        f for f in profile.packages.package(file.directory, file.clause) if not profile.is_test(str(f.path), repo_dir)
    ]
    accessor = judge.declaration.node
    writers: set[str] = set()
    methods: set[str] = set()
    bodies: dict[str, list[Node]] = {}
    for package_file in package_files:
        for declaration in package_file.root.named_children:
            if declaration.type == "var_declaration":
                for spec in _specs(declaration, "var_spec"):
                    if any(_text(n) in judge.stores for n in spec.children_by_field_name("name")) and _spells(spec, flag_key, spelled, file.directory):
                        return f"has a store of flag values set with `{flag_key}` where it is declared"
                continue
            if declaration.type not in ("function_declaration", "method_declaration"):
                continue
            if declaration.start_byte == accessor.start_byte and str(package_file.path) == str(judge.file.path):
                continue
            named = declaration.child_by_field_name("name")
            body = declaration.child_by_field_name("body")
            if named is None or body is None:
                continue
            bodies.setdefault(_text(named), []).append(body)
            if declaration.type == "method_declaration":
                methods.add(_text(named))
            if _writes(body, judge.stores):
                writers.add(_text(named))
    # A function of the package that calls a writer writes too.
    grown = True
    while grown:
        grown = False
        for function, found in bodies.items():
            if function in writers:
                continue
            if any(_calls(body, writers, None, methods) for body in found):
                writers.add(function)
                grown = True
    for function in sorted(writers):
        if any(_spells(body, flag_key, spelled, file.directory) for body in bodies.get(function, [])):
            return f"has `{function}`, which writes the store of flag values, set `{flag_key}` itself"
    if not writers:
        return None
    pinned = _pinned_by_a_caller(profile, repo_dir, file, writers, methods & writers, flag_key, spelled)
    if pinned is not None:
        return f"has its store of flag values written for `{flag_key}` by production code ({pinned})"
    return None


def _linknamed(profile, repo_dir: str, registry_file) -> str | None:
    """A Go file of the checkout (test files included) holding a ``//go:linkname`` whose
    target is in the registry's package (``<import path>.<anything>``), by path; any
    ``//go:linkname`` with a target when the package's import path is not known. None
    when there is none."""
    import re

    from flag_cleanup import source_index

    module = registry_file.module
    imported = module.import_path(registry_file.directory) if module is not None else None
    memo = profile.__dict__.setdefault("_go_registry_linknames", {})
    if imported not in memo:
        directive = re.compile(r"^\s*//go:linkname\s+\S+\s+(\S+)", re.M)
        memo[imported] = None
        for source in source_index.files(repo_dir, (".go",), with_ignored=True):
            try:
                text = source.path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if "go:linkname" not in text:
                continue
            for target in directive.findall(text):
                if imported is None or target.startswith(imported + "."):
                    memo[imported] = str(source.path)
                    break
            if memo[imported] is not None:
                break
    return memo[imported]


def _literal_holds(literal: Node, flag_key: str, constants: dict[str, str | None]) -> bool:
    body = literal.child_by_field_name("body")
    if body is None:
        return False
    for element in body.named_children:
        if element.type != "keyed_element":
            continue
        parts = [c for c in element.named_children if c.type != "comment"]
        if not parts:
            continue
        key = parts[0]
        if key.type == "literal_element" and key.named_children:
            key = key.named_children[0]
        if key.type in ("interpreted_string_literal", "raw_string_literal") and _string(key) == flag_key:
            return True
        if key.type == "identifier" and local_binding(key, _text(key)) is None and constants.get(_text(key)) == flag_key:
            return True
    return False


def _key_constants(profile, repo_dir: str, flag_key: str) -> dict[str, frozenset[str]]:
    """The production constants that hold ``flag_key`` (one set to another such constant
    included, by name): name -> the directories of the packages declaring one of the name.

    Only files whose text holds the key or the name of a constant already found are parsed:
    a declaration holding the key spells it, or the name it is set to, so this is the same
    set as reading every ``const`` (and a fraction of the parse on a large checkout)."""
    memo = profile.__dict__.setdefault("_go_registry_constants", {})
    if flag_key in memo:
        return memo[flag_key]
    from pathlib import Path

    from flag_cleanup import syntax

    sources = [(path, text) for path, text in profile._production_sources(repo_dir) if text is not None and "const" in text]
    parsed: dict[str, list[tuple[str, Node, str]]] = {}
    found: dict[str, set[str]] = {}
    tokens = {flag_key}
    while tokens:
        for path, text in sources:
            if path in parsed or not any(token in text for token in tokens):
                continue
            root = syntax._parse(text, "go")
            directory = str(Path(path).resolve().parent)
            specs: list[tuple[str, Node, str]] = []
            for declaration in root.named_children:
                if declaration.type != "const_declaration":
                    continue
                for spec in _specs(declaration, "const_spec"):
                    names = [n for n in spec.children_by_field_name("name") if n.type == "identifier"]
                    value = spec.child_by_field_name("value")
                    items = [c for c in value.named_children if c.type != "comment"] if value is not None else []
                    if len(items) == len(names):
                        specs += [(_text(n), v, directory) for n, v in zip(names, items)]
            parsed[path] = specs
        before = {name: set(directories) for name, directories in found.items()}
        grown = True
        while grown:
            grown = False
            for specs in parsed.values():
                for name, value, directory in specs:
                    if directory in found.get(name, ()):
                        continue
                    if _string(value) == flag_key or (
                        value.type == "identifier" and _text(value) in found
                    ) or (
                        value.type == "selector_expression"
                        and (f := value.child_by_field_name("field")) is not None
                        and _text(f) in found
                    ):
                        found.setdefault(name, set()).add(directory)
                        grown = True
        tokens = {name for name in found if name not in before}
    memo[flag_key] = {name: frozenset(directories) for name, directories in found.items()}
    return memo[flag_key]


def _spells(node: Node, flag_key: str, constants: dict[str, frozenset[str]], directory) -> bool:
    """Whether ``node``, in a file of ``directory``, spells ``flag_key``: a string of it, a
    name of a constant of its own package holding it (not bound locally), or ``q.Name`` with
    ``Name`` an exported constant of any package holding it."""
    here = str(directory.resolve())
    for inner in cross_file_keys.walk(node):
        if inner.type in ("interpreted_string_literal", "raw_string_literal") and _string(inner) == flag_key:
            return True
        name = _text(inner)
        if name not in constants:
            continue
        if inner.type == "identifier" and here in constants[name] and local_binding(inner, name) is None:
            return True
        if inner.type == "field_identifier" and name[:1].isupper():
            return True
    return False


def _rooted(node: Node, names: set[str]) -> bool:
    """``x``, ``x[i]``, ``x[i][j]``… with ``x`` one of ``names``."""
    while node.type in ("index_expression", "parenthesized_expression"):
        inner = node.child_by_field_name("operand") if node.type == "index_expression" else (node.named_children[0] if node.named_children else None)
        if inner is None:
            return False
        node = inner
    return node.type == "identifier" and _text(node) in names


def _writes(body: Node, stores: set[str]) -> bool:
    """Whether a function body may write one of the ``stores``: assigns into it (or into a
    local bound to a part of it), reassigns it, takes its address, hands it or a part of it
    to a call (``len`` aside) or out of the function. Reading an entry, ranging over it and
    comparing it are no writes."""
    aliases = set(stores)
    grown = True
    while grown:
        grown = False
        for node in cross_file_keys.walk(body):
            if node.type not in ("short_var_declaration", "assignment_statement"):
                continue
            left = node.child_by_field_name("left")
            right = node.child_by_field_name("right")
            lefts = [c for c in left.named_children if c.type != "comment"] if left is not None else []
            rights = [c for c in right.named_children if c.type != "comment"] if right is not None else []
            if len(lefts) == len(rights):
                for target, value in zip(lefts, rights):
                    if target.type == "identifier" and _text(target) not in aliases and _rooted(value, aliases):
                        aliases.add(_text(target))
                        grown = True
    for node in cross_file_keys.walk(body):
        if node.type != "identifier" or _text(node) not in aliases:
            continue
        outer = node
        while outer.parent is not None and outer.parent.type == "index_expression" and outer.parent.child_by_field_name("operand") == outer:
            outer = outer.parent
        if _written(outer, node, stores):
            return True
    return False


def _written(outer: Node, name: Node, stores: set[str]) -> bool:
    parent = outer.parent
    if parent is None:
        return True
    if parent.type == "expression_list":
        statement = parent.parent
        if statement is not None and statement.type in ("assignment_statement", "short_var_declaration"):
            if statement.child_by_field_name("left") == parent:
                # Into it, or the store itself reassigned; a local alias rebound is no write.
                return outer.type == "index_expression" or _text(name) in stores
            return _bound_to_a_local(statement, parent, outer)
        if statement is not None and statement.type == "return_statement":
            return True
        return True
    if parent.type in ("assignment_statement", "short_var_declaration"):
        return _bound_to_a_local(parent, None, outer)
    if parent.type in ("inc_statement", "dec_statement", "return_statement"):
        return True
    if parent.type == "range_clause" and parent.child_by_field_name("right") == outer:
        return False
    if parent.type == "argument_list":
        call = parent.parent
        function = call.child_by_field_name("function") if call is not None else None
        return not (function is not None and function.type == "identifier" and _text(function) == "len")
    if parent.type == "unary_expression":
        return _text(parent.child_by_field_name("operator")) == "&"
    if parent.type in ("binary_expression", "if_statement", "expression_statement", "parenthesized_expression"):
        return False
    if parent.type == "index_expression" and parent.child_by_field_name("index") == outer:
        return False  # used as another map's key
    return True


def _bound_to_a_local(statement: Node, values: Node | None, outer: Node) -> bool:
    """Whether ``outer`` on the right of ``statement`` is bound to anything but a plain name."""
    left = statement.child_by_field_name("left")
    lefts = [c for c in left.named_children if c.type != "comment"] if left is not None else []
    rights = [c for c in values.named_children if c.type != "comment"] if values is not None else [outer]
    if len(lefts) != len(rights) and len(rights) == 1:
        return not all(t.type == "identifier" for t in lefts)  # `v, ok := m[k]`
    for target, value in zip(lefts, rights):
        if value.id == outer.id:
            return target.type != "identifier"
    return True


def _calls(body: Node, names: set[str], qualifiers: set[str] | None, methods: set[str]) -> bool:
    """Whether ``body`` calls one of ``names``: a function bare (``qualifiers`` None: in the
    registry's package) or as ``q.name`` with ``q`` one of ``qualifiers`` (an import of it),
    and one of ``methods`` (the names that are methods) on any value."""
    for node in cross_file_keys.walk(body):
        if node.type != "call_expression":
            continue
        function = node.child_by_field_name("function")
        if function is None:
            continue
        if function.type == "identifier":
            if qualifiers is None and _text(function) in names and local_binding(function, _text(function)) is None:
                return True
            continue
        if function.type != "selector_expression":
            continue
        field_node = function.child_by_field_name("field")
        operand = function.child_by_field_name("operand")
        if field_node is None or operand is None or _text(field_node) not in names:
            continue
        if _text(field_node) in methods:
            return True  # a method of the name, on a value this does not type
        if (
            qualifiers is not None
            and operand.type == "identifier"
            and _text(operand) in qualifiers
            and local_binding(operand, _text(operand)) is None
        ):
            return True
    return False


def _pinned_by_a_caller(
    profile, repo_dir: str, registry_file, writers: set[str], methods: set[str], flag_key: str, spelled: dict[str, frozenset[str]]
) -> str | None:
    """A production declaration that calls one of the store's ``writers`` and spells the
    key, as ``path: name``; None when there is none."""
    import re
    from pathlib import Path

    from flag_cleanup import go_module

    called = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in sorted(writers)) + r")\s*\(")
    spelling = [f'"{flag_key}"', f"`{flag_key}`", *spelled]
    directory = registry_file.directory.resolve()
    for path, text in profile._production_sources(repo_dir):
        if text is None or not called.search(text) or not any(s in text for s in spelling):
            continue
        file = profile.packages.file(Path(path), text)
        if file is None:
            return f"{path}: a file this cannot parse"
        if file.directory.resolve() == directory and file.clause == registry_file.clause:
            qualifiers = None
        else:
            qualifiers = set()
            for spec in cross_file_keys.walk(file.root):
                if spec.type != "import_spec":
                    continue
                alias = spec.child_by_field_name("name")
                path_node = spec.child_by_field_name("path")
                bound = _text(alias) if alias is not None else None
                if path_node is None:
                    continue
                resolved = go_module.resolve(_text(path_node).strip('"`'), file.module, profile.packages.stop) if file.module is not None else None
                if resolved is not None and resolved.resolve() == directory:
                    qualifiers.add(bound or registry_file.clause)
            if not qualifiers:
                continue
        for declaration in file.root.named_children:
            if _spells(declaration, flag_key, spelled, file.directory) and _calls(declaration, writers, qualifiers, methods):
                named = declaration.child_by_field_name("name")
                return f"{path}: {_text(named) if named is not None else declaration.type}"
    return writer_arguments_held(
        profile, repo_dir, writers, flag_key, spelled,
        home=(registry_file.directory, registry_file.clause), methods=frozenset(methods),
    )


def writer_arguments_held(
    profile, repo_dir: str, writers: set[str], flag_key: str, spelled: dict[str, frozenset[str]],
    positions: dict[str, int] | None = None,
    *, home=None, methods: frozenset[str] = frozenset(), receiver_ok=None,
) -> str | None:
    """A production call of one of ``writers`` an argument of which (the one at ``positions``
    for a writer listed there, every one otherwise) may hold a key fixed in the code that
    no declaration spells: a package ``var``, or a function of the checkout whose body spells
    the key or returns a package ``var``, reached through the argument's locals
    (:func:`code_held`). As ``path: name (why)``; None when there is none.

    The calling declaration's own spelling of the key is :func:`_pinned_by_a_caller`'s; this
    is what a value one step away hides from it (``var name = "k"; Set(org, name, true)``).
    A value a writer is handed at run time (a request's, a file's rows) passes.

    Only a call that can run a writer counts: a bare call in the writers' package (``home``,
    its directory and clause), ``q.Name`` with ``q`` an import of it, or a method writer
    (``methods``) on a value ``receiver_ok`` accepts (every value when None). A same-named
    function of another package (``header.Set(k, v)``) is not one."""
    import os
    import re
    from pathlib import Path

    from flag_cleanup import source_index

    if not writers:
        return None
    called = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in sorted(writers)) + r")\s*\(")
    for path, text in profile._production_sources(repo_dir):
        if text is None or not called.search(text):
            continue
        file = profile.packages.file(Path(path), text)
        if file is None:
            return f"{path}: a file this cannot parse"
        for node in cross_file_keys.walk(file.root):
            if node.type != "call_expression":
                continue
            function = node.child_by_field_name("function")
            if function is None:
                continue
            if function.type == "identifier":
                name = _text(function)
                if local_binding(function, name) is not None or name not in writers or name in methods:
                    continue
                if home is not None and (file.directory.resolve() != home[0].resolve() or file.clause != home[1]):
                    continue
            elif function.type == "selector_expression" and function.child_by_field_name("field") is not None:
                name = _text(function.child_by_field_name("field"))
                if name not in writers:
                    continue
                operand = function.child_by_field_name("operand")
                imported = (
                    profile.packages.imported(file, _text(operand))
                    if operand is not None and operand.type == "identifier" and local_binding(operand, _text(operand)) is None
                    else None
                )
                if imported is not None:
                    if name in methods or (home is not None and (imported.directory.resolve() != home[0].resolve() or imported.clause != home[1])):
                        continue
                elif name not in methods or (receiver_ok is not None and operand is not None and not receiver_ok(operand, file)):
                    continue
            else:
                continue
            arguments = [c for c in node.child_by_field_name("arguments").named_children if c.type != "comment"]
            at = (positions or {}).get(name)
            for index, argument in enumerate(arguments):
                if at is not None and index != at:
                    continue
                why = code_held(profile, file, argument, flag_key, spelled)
                if why is not None:
                    owner = node
                    while owner.parent is not None and owner.parent.type != "source_file":
                        owner = owner.parent
                    named = owner.child_by_field_name("name")
                    shown = os.path.relpath(path, source_index.checkout_root(repo_dir))
                    return f"{shown}: {_text(named) if named is not None else owner.type} hands `{name}` {why}"
    return None


def code_held(
    profile, file, node: Node, flag_key: str, spelled: dict[str, frozenset[str]], depth: int = 0, seen: set | None = None
) -> str | None:
    """Why ``node`` (an argument) may hold a key fixed in the code, or None: it reads a
    package-level ``var`` of the checkout, or calls a function or method of the checkout
    whose body spells ``flag_key`` or returns a package ``var``, directly or through the
    values of the locals it reads (every ``:=``, ``=`` and ``range`` that binds them in
    their function). A local already followed is not followed again (``x = x + 1``); deeper
    than eight locals is not followed: refused."""
    if depth > 8:
        return "a value bound through more locals than this follows"
    seen = set() if seen is None else seen
    for inner in cross_file_keys.walk(node):
        if inner.type == "func_literal":
            return "a function literal"
        if inner.type == "identifier":
            name = _text(inner)
            parent = inner.parent
            if parent is not None and parent.type == "call_expression" and parent.child_by_field_name("function") == inner:
                why = _called_holds(profile, file, inner, None, flag_key, spelled)
                if why is not None:
                    return why
                continue
            if parent is not None and parent.type == "selector_expression" and parent.child_by_field_name("operand") == inner:
                if local_binding(inner, name) is None and profile.packages.imported(file, name) is not None:
                    continue  # `pkg.X`: judged as the selector
            bound = local_binding(inner, name)
            if bound is None:
                if file.clause is not None and profile.packages.package_var_binding(file.directory, file.clause, name) is not None:
                    return f"the package variable `{name}`"
                continue
            binders = tuple((b.start_byte, b.end_byte) for b in _binders(inner, name))
            if binders and binders in seen:
                continue
            seen.add(binders)
            for value in _local_values(inner, name):
                why = code_held(profile, file, value, flag_key, spelled, depth + 1, seen)
                if why is not None:
                    return why
            continue
        if inner.type == "selector_expression":
            operand, field_node = inner.child_by_field_name("operand"), inner.child_by_field_name("field")
            if operand is None or field_node is None:
                continue
            parent = inner.parent
            called = parent is not None and parent.type == "call_expression" and parent.child_by_field_name("function") == inner
            if operand.type != "identifier" or local_binding(operand, _text(operand)) is not None:
                if called:
                    # `x.M(…)`: any method of the checkout of that name may be what runs.
                    why = _called_holds(profile, file, field_node, None, flag_key, spelled)
                    if why is not None:
                        return why
                continue
            imported = profile.packages.imported(file, _text(operand))
            if imported is None:
                continue
            parent = inner.parent
            if parent is not None and parent.type == "call_expression" and parent.child_by_field_name("function") == inner:
                why = _called_holds(profile, file, field_node, imported, flag_key, spelled)
                if why is not None:
                    return why
                continue
            if profile.packages.package_var_binding(imported.directory, imported.clause, _text(field_node)) is not None:
                return f"the package variable `{_text(inner)}`"
    return None


def _binders(use: Node, name: str) -> list[Node]:
    from flag_cleanup.go_scope import local_binders

    return local_binders(use, name)


def _local_values(use: Node, name: str) -> list[Node]:
    """Every value a local is bound or assigned in its function: the ``:=``/``var`` value
    (or the one call of a multi-name ``:=``), the range expression it iterates, and the
    right side of each ``=`` to it."""
    from flag_cleanup.go_scope import local_binders

    values: list[Node] = []
    function = use
    while function is not None and function.type not in ("function_declaration", "method_declaration", "func_literal"):
        function = function.parent
    for binder in local_binders(use, name):
        holder = binder.parent
        statement = holder.parent if holder is not None and holder.type == "expression_list" else holder
        if statement is None:
            continue
        if statement.type == "range_clause":
            right = statement.child_by_field_name("right")
            if right is not None:
                values.append(right)
        elif statement.type in ("short_var_declaration", "var_spec"):
            right = statement.child_by_field_name("right") or statement.child_by_field_name("value")
            if right is not None:
                values.extend(c for c in right.named_children if c.type != "comment")
    if function is not None:
        for node in cross_file_keys.walk(function):
            if node.type != "assignment_statement":
                continue
            left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
            if left is None or right is None:
                continue
            if any(c.type == "identifier" and _text(c) == name for c in left.named_children):
                values.extend(c for c in right.named_children if c.type != "comment")
    return values


def _called_holds(profile, file, callee: Node, imported, flag_key: str, spelled: dict[str, frozenset[str]]) -> str | None:
    """Why a call of ``callee`` (a bare name, a package's ``F`` or a method's name) may
    return a key fixed in the code: a declaration of the checkout it may run spells
    ``flag_key``, or returns a package ``var``."""
    name = _text(callee)
    if callee.type == "identifier" and local_binding(callee, name) is not None:
        return None  # a function value held in a local: its source is judged where it is bound
    declarations, unparsed = profile.declarations(profile.repo_dir, name)
    if unparsed is not None:
        return f"a call of `{name}`, which a file that does not parse may declare"
    for declaration in declarations:
        here = declaration.context[0]
        if callee.type == "identifier" and (declaration.node.type != "function_declaration" or here.directory.resolve() != file.directory.resolve() or here.clause != file.clause):
            continue
        if imported is not None and (declaration.node.type != "function_declaration" or here.directory.resolve() != imported.directory.resolve() or here.clause != imported.clause):
            continue
        if callee.type == "field_identifier" and imported is None and declaration.node.type != "method_declaration":
            continue
        body = declaration.body
        if body is None:
            continue
        if _spells(body, flag_key, spelled, here.directory):
            return f"a call of `{name}`, whose body names the key"
        for returned in cross_file_keys.walk(body):
            if returned.type != "return_statement":
                continue
            listed = next((c for c in returned.named_children if c.type == "expression_list"), returned)
            for value in listed.named_children:
                root = _value_root(value)
                if (
                    root is not None
                    and local_binding(root, _text(root)) is None
                    and here.clause is not None
                    and profile.packages.package_var_binding(here.directory, here.clause, _text(root)) is not None
                ):
                    return f"a call of `{name}`, which returns the package variable `{_text(root)}`"
    return None


def _value_root(value: Node) -> Node | None:
    """The identifier a returned value IS, through parentheses, calls of one argument (a
    conversion among them), fields and indexes (``name``, ``Flag(name)``, ``cfg.Key``,
    ``keys[0]``); None for any other value (``DB.Find(&rows).Error`` is what the call answers,
    not ``DB``: a receiver is not followed)."""
    node = value
    while True:
        if node.type == "parenthesized_expression" and node.named_children:
            node = node.named_children[0]
        elif node.type == "selector_expression" and node.child_by_field_name("operand") is not None:
            node = node.child_by_field_name("operand")
        elif node.type == "index_expression" and node.child_by_field_name("operand") is not None:
            node = node.child_by_field_name("operand")
        elif node.type == "call_expression":
            arguments = node.child_by_field_name("arguments")
            items = [c for c in arguments.named_children if c.type != "comment"] if arguments is not None else []
            # `T(x)` keeps x; a call of one argument is followed to it as well (it may be a
            # conversion this cannot tell from a function), anything else answers its own value.
            if len(items) != 1:
                return None
            node = items[0]
        elif node.type == "identifier":
            return node
        else:
            return None
