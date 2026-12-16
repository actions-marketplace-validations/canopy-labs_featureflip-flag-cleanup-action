"""Whether every reference to a module is one that cannot hold its object.

A mock whose factory hands out nothing but the module's own original
(``vi.mock("./lib", async (o) => ({ ...(await o()) }))``) leaves every export
the real one, but the module it installs is a plain, writable object. A test
that holds that object could put a stand-in in an export's place, so the
mock counts as no stand-in only while nothing can hold it.

That is decided by a WHITELIST, not by looking for writes: every reference
to one of the modules, in every TypeScript or JavaScript file of the
checkout, must be one of the forms below, and anything else (a default
import, ``import x = require``, ``require``, a literal ``import()`` whatever
follows it, ``export * as``, a runner's ``importMock``, a glob or
``require.context`` directory holding the module, a call of any other
function with the module's path) answers no.

* a named import or re-export (``import { A, B as C }``, ``export { A }``),
  except one of ``default``;
* a type-only import or a type position (``typeof import("./lib")``);
* a side-effect import (``import "./lib"``) and ``export * from``, which
  hand on bindings, not the object;
* a runner's mock call naming it (``vi.mock``, ``jest.doMock``, ``unmock``):
  the callers judge each mock call on its own;
* the original loaded inside a mock factory (``importActual``,
  ``requireActual``) and only spread there, directly or through a ``const``;
* a namespace import (``import * as lib``) whose every use reads one member
  other than ``default`` (``lib.useFlag``), spreads it, names its type, or
  spies on a member named by a literal (``vi.spyOn(lib, "other")``) that is
  not one of the callee's names.

A loader call (``import()``, ``require`` and the runners') whose specifier is
not a literal could load any module, and so could any reference whose
specifier lands where it cannot be told (an alias with several targets). It answers no in the package (nearest
``package.json``) of one of the modules, and in another package when a file of
such a package imports that package: by a relative path into it, by a
specifier its path mappings or the runner's aliases resolve into it, or by
its name where that name leads to it (an installed link, or, with nothing
installed, one workspace listing both).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from tree_sitter import Node

from flag_cleanup import source_index

#: The suffixes a reference can be written in.
SUFFIXES = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts")

#: Calls that hand out a module object for the specifier they are passed.
_LOADERS = frozenset({"require", "importActual", "importMock", "requireActual", "requireMock", "createMockFromModule"})

#: Loaders a mock factory may use for the module's own original.
_ORIGINALS = frozenset({"importActual", "requireActual"})

#: Runner calls that declare or drop a mock of the module they name.
_MOCK_CALLS = frozenset({"mock", "doMock", "unmock", "doUnmock", "unstable_mockModule", "setMock"})

#: Where a member expression is written rather than read.
_WRITTEN = frozenset(
    {"array_pattern", "object_pattern", "pair_pattern", "assignment_pattern", "rest_pattern", "update_expression"}
)


@dataclass(frozen=True)
class _Reference:
    #: The specifier, or None when it is computed.
    specifier: str | None
    #: Whether the form is on the whitelist whatever module it names.
    allowed: bool
    #: For a namespace import: the member names it spies on.
    spied: frozenset[str] = frozenset()
    #: A path-like string handed to a call this does not know: a reference
    #: only if it lands on one of the modules.
    loose: bool = False
    #: A glob or directory a bundler or runner loads every module under
    #: (``import.meta.glob``, ``require.context``): ``specifier`` is the
    #: directory part before the first glob character.
    directory: bool = False


@dataclass
class _Facts:
    references: list[_Reference] = field(default_factory=list)
    #: Every literal specifier the file imports, requires or loads.
    specifiers: list[str] = field(default_factory=list)


def only_named(repo_dir: str, modules: frozenset[str], names: frozenset[str], resolve) -> bool:
    """Whether every reference to one of ``modules`` (resolved paths) in the
    checkout at ``repo_dir`` is on the whitelist. ``resolve(path, specifier)``
    returns ``(computed, resolved path or None)``."""
    if not modules:
        return True
    stems = _stems(modules)
    roots = {_package_root(m) for m in modules}
    computed_roots: set[str | None] = set()
    facts_by_path: dict[str, _Facts] = {}
    for path in _listing(repo_dir):
        facts = _facts(path)
        if facts is None:
            return False  # a file that cannot be read could reference anything
        facts_by_path[path] = facts
        for reference in facts.references:
            if reference.specifier is None:
                computed_roots.add(_package_root(path))
                continue
            if reference.directory:
                if not reference.specifier.startswith("."):
                    computed_roots.add(_package_root(path))  # an aliased glob
                    continue
                under = os.path.realpath(os.path.join(os.path.dirname(path), reference.specifier))
                if any(m == under or m.startswith(under.rstrip(os.sep) + os.sep) for m in modules):
                    return False
                continue
            if reference.allowed and not (reference.spied & names):
                continue
            if reference.loose and _last_segment(reference.specifier) not in stems:
                continue
            computed, target = resolve(path, reference.specifier)
            if computed:
                # Where it lands cannot be told (an alias with several
                # targets): as a specifier that is not a literal.
                computed_roots.add(_package_root(path))
            elif target in modules:
                return False
    if computed_roots & roots:
        return False
    others = {root for root in computed_roots if root is not None and root not in roots}
    if others and _imported_from(others, roots, facts_by_path, resolve):
        return False
    return True


def _imported_from(others: set[str], roots: set[str | None], facts_by_path: dict[str, _Facts], resolve) -> bool:
    """Whether a file in one of ``roots`` imports one of the packages at
    ``others``: by a relative path into it, by a specifier the checkout's
    path mappings or runner aliases resolve into it, or by its name."""
    named = {}
    for root in others:
        name = _package_name(root)
        if name:
            named[name] = root
    for path, facts in facts_by_path.items():
        if _package_root(path) not in roots:
            continue
        for specifier in facts.specifiers:
            if specifier.startswith("."):
                landed = os.path.realpath(os.path.join(os.path.dirname(path), specifier))
                if _owner(landed) in others:
                    return True
            else:
                computed, target = resolve(path, specifier)
                if not computed and target is not None and _package_root(target) in others:
                    return True
                for name, root in named.items():
                    if (specifier == name or specifier.startswith(name + "/")) and _links(path, name, root):
                        return True
    return False


def _links(importer: str, name: str, root: str) -> bool:
    """Whether the package ``name`` that ``importer`` imports is the one at
    ``root``: the ``node_modules`` entry Node would find leads there, or,
    with none installed, both belong to one workspace (where the install
    links it). Otherwise it is a published copy, which holds none of the
    files here."""
    for directory in Path(importer).resolve().parents:
        entry = directory / "node_modules" / name
        if entry.exists():
            return os.path.realpath(entry) == root
    return _same_workspace(_package_root(importer), root)


def _same_workspace(one: str | None, other: str) -> bool:
    """Whether a workspace above both lists each (its root counts as one
    of its own); a pnpm workspace is taken to list every package below it."""
    import fnmatch
    import json

    if one is None:
        return False
    for directory in Path(other).parents:
        if (directory / "pnpm-workspace.yaml").is_file():
            return one == str(directory) or one.startswith(str(directory) + os.sep)
        try:
            data = json.loads((directory / "package.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        patterns = data.get("workspaces") if isinstance(data, dict) else None
        if isinstance(patterns, dict):
            patterns = patterns.get("packages")
        if not isinstance(patterns, list):
            continue
        base = str(directory)

        def member(path: str) -> bool:
            if path == base:
                return True
            relative = os.path.relpath(path, base)
            return not relative.startswith("..") and any(
                isinstance(p, str) and fnmatch.fnmatch(relative, p.rstrip("/")) for p in patterns
            )

        return member(one) and member(other)
    return False


def _listing(repo_dir: str) -> list[str]:
    return [str(listed.path) for listed in source_index.files(repo_dir, SUFFIXES)]


def _facts(path: str) -> _Facts | None:
    """The references in the file at ``path``, kept for the run while the
    file is unchanged on disk."""
    memo = source_index.run_memo("ts_chain_references.facts")
    try:
        status = os.stat(path)
    except OSError:
        return None
    stamp = (status.st_mtime_ns, status.st_size, status.st_ino)
    if memo is not None and path in memo and memo[path][0] == stamp:
        return memo[path][1]
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    facts = _read(text, _grammar(path))
    if memo is not None:
        memo[path] = (stamp, facts)
    return facts


def _grammar(path: str) -> str:
    from flag_cleanup.ts_default_arguments import _grammar as grammar

    return grammar(path)


def _read(text: str, grammar: str) -> _Facts:
    from flag_cleanup.ts_default_arguments import _parse, _walk

    root = _parse(text, grammar)
    facts = _Facts()
    for node in _walk(root):
        if node.type == "import_statement":
            _import(node, root, facts)
        elif node.type == "export_statement":
            _export(node, facts)
        elif node.type == "call_expression":
            _call(node, root, facts)
    return facts


def _string(node: Node | None) -> str | None:
    from flag_cleanup import ts_mock_config

    return ts_mock_config.plain_string(node) if node is not None else None


def _import(node: Node, root: Node, facts: _Facts) -> None:
    require = next((c for c in node.named_children if c.type == "import_require_clause"), None)
    if require is not None:
        specifier = _string(next((c for c in require.named_children if c.type == "string"), None))
        facts.references.append(_Reference(specifier, False))
        if specifier is not None:
            facts.specifiers.append(specifier)
        return
    specifier = _string(node.child_by_field_name("source"))
    if specifier is None:
        facts.references.append(_Reference(None, False))
        return
    facts.specifiers.append(specifier)
    if any(c.type == "type" for c in node.children):
        facts.references.append(_Reference(specifier, True))  # `import type …`
        return
    clause = next((c for c in node.named_children if c.type == "import_clause"), None)
    if clause is None:
        facts.references.append(_Reference(specifier, True))  # `import "./lib"`
        return
    for part in clause.named_children:
        if part.type == "identifier":
            facts.references.append(_Reference(specifier, False))  # a default import
        elif part.type == "named_imports":
            facts.references.append(_Reference(specifier, not _names_default(part)))
        elif part.type == "namespace_import":
            name = next((c for c in part.named_children if c.type == "identifier"), None)
            if name is None:
                facts.references.append(_Reference(specifier, False))
                continue
            spied = _namespace_uses(name.text, root)
            facts.references.append(
                _Reference(specifier, spied is not None, frozenset() if spied is None else spied)
            )
        else:
            facts.references.append(_Reference(specifier, False))


def _names_default(named: Node) -> bool:
    """Whether named imports or exports take or give ``default``."""
    for specifier in named.named_children:
        for part in specifier.named_children:
            if part.text in (b"default", b'"default"', b"'default'"):
                return True
    return False


def _export(node: Node, facts: _Facts) -> None:
    specifier = _string(node.child_by_field_name("source"))
    if node.child_by_field_name("source") is None:
        return
    if specifier is None:
        facts.references.append(_Reference(None, False))
        return
    facts.specifiers.append(specifier)
    if any(c.type == "namespace_export" for c in node.named_children):
        facts.references.append(_Reference(specifier, False))  # `export * as lib from`
        return
    clause = next((c for c in node.named_children if c.type == "export_clause"), None)
    facts.references.append(_Reference(specifier, clause is None or not _names_default(clause)))


def _call(node: Node, root: Node, facts: _Facts) -> None:
    from flag_cleanup.ts_default_arguments import _called_name

    function = node.child_by_field_name("function")
    arguments = node.child_by_field_name("arguments")
    if function is None or arguments is None or arguments.type != "arguments":
        return
    passed = [c for c in arguments.named_children if c.type != "comment"]
    if not passed:
        return
    if _in_a_type(node):
        return
    name = "import" if function.type == "import" else _called_name(function)
    specifier = _string(passed[0])
    if name == "import" or name in _LOADERS:
        if specifier is not None:
            facts.specifiers.append(specifier)
        allowed = name in _ORIGINALS and specifier is not None and _spread_original(node)
        facts.references.append(_Reference(specifier, allowed))
    elif name in _MOCK_CALLS:
        if specifier is not None:
            facts.references.append(_Reference(specifier, True))
    elif b"".join(function.text.split()) in _GLOBS:
        # `import.meta.glob("./lib/*.ts")`, `require.context("./lib")`: every
        # module under the directory, loaded through the runner's mocks.
        texts = [_string(c) for c in passed[0].named_children] if passed[0].type == "array" else [specifier]
        for text in texts:
            facts.references.append(_Reference(None if text is None else _glob_directory(text), False, directory=True))
    elif specifier is not None and _path_like(specifier):
        if "*" in specifier:  # `?` and `[` are common in URLs
            facts.references.append(_Reference(_glob_directory(specifier), False, directory=True))
        else:
            facts.references.append(_Reference(specifier, False, loose=True))


#: Calls that load every module a glob or a directory names.
_GLOBS = frozenset({b"import.meta.glob", b"import.meta.globEager", b"require.context"})

_GLOB_CHARACTERS = "*?[]{}!"


def _glob_directory(text: str) -> str:
    """The directory part of a glob before its first glob character."""
    text = text.lstrip("!")
    cut = min((text.index(c) for c in _GLOB_CHARACTERS if c in text), default=len(text))
    head = text[:cut]
    return head if cut == len(text) else head.rsplit("/", 1)[0] if "/" in head else "."


def _path_like(text: str) -> bool:
    return bool(text) and not any(c.isspace() for c in text) and (text[0] in "./@~#" or "/" in text)


def _in_a_type(node: Node) -> bool:
    while node.parent is not None:
        node = node.parent
        if node.type in ("type_query", "type_arguments", "type_annotation", "type_alias_declaration"):
            return True
    return False


def _spread_original(call: Node) -> bool:
    """Whether a loader call inside a mock factory is only spread there:
    directly, or through a ``const`` read nowhere but in a spread."""
    from flag_cleanup.ts_default_arguments import _MOCKERS, _called_name, _walk

    node = call
    while node.parent is not None and node.parent.type in ("await_expression", "parenthesized_expression"):
        node = node.parent
    factory = node.parent
    while factory is not None and not (
        factory.type == "arguments"
        and factory.parent is not None
        and factory.parent.type == "call_expression"
        and _called_name(factory.parent.child_by_field_name("function")) in _MOCKERS
    ):
        factory = factory.parent
    if factory is None:
        return False
    parent = node.parent
    if parent is None:
        return False
    if parent.type == "spread_element":
        return True
    if parent.type != "variable_declarator" or parent.child_by_field_name("value") != node:
        return False
    name = parent.child_by_field_name("name")
    if name is None or name.type != "identifier":
        return False
    uses = [
        n for n in _walk(factory)
        if n.type in ("identifier", "shorthand_property_identifier") and n.text == name.text and n != name
    ]
    return bool(uses) and all(n.type == "identifier" and n.parent.type == "spread_element" for n in uses)


def _namespace_uses(name: bytes, root: Node) -> frozenset[str] | None:
    """The member names a namespace import ``name`` is spied on by, when its
    every use is on the whitelist; None otherwise."""
    from flag_cleanup.ts_default_arguments import _called_name, _walk

    spied: set[str] = set()
    for node in _walk(root):
        if node.type not in ("identifier", "shorthand_property_identifier") or node.text != name:
            continue
        parent = node.parent
        if parent is None:
            return None
        if parent.type in ("namespace_import", "type_query", "nested_type_identifier", "spread_element"):
            continue
        if parent.type in ("member_expression", "subscript_expression") and parent.child_by_field_name("object") == node:
            if parent.type == "member_expression":
                member = parent.child_by_field_name("property")
                read = member.text if member is not None else None
            else:
                # `ns[k]` could be `ns["default"]`: only a literal index is read.
                index = parent.child_by_field_name("index")
                literal = _string(index) if index is not None and index.type == "string" else None
                read = literal.encode("utf-8") if literal is not None else None
            if read is None or read == b"default" or not _read_only(parent):
                return None
            continue
        if parent.type == "arguments" and node.type == "identifier":
            call = parent.parent
            items = [c for c in parent.named_children if c.type != "comment"]
            if (
                call is not None
                and call.type == "call_expression"
                and _called_name(call.child_by_field_name("function")) == "spyOn"
                and len(items) >= 2
                and items[0] == node
                and _string(items[1]) is not None
            ):
                spied.add(_string(items[1]))
                continue
        return None
    return frozenset(spied)


def _read_only(member: Node) -> bool:
    """Whether a member expression is read, not written, assigned through,
    updated or deleted."""
    parent = member.parent
    if parent is None:
        return True
    if parent.type in ("assignment_expression", "augmented_assignment_expression"):
        return parent.child_by_field_name("left") != member
    if parent.type in _WRITTEN:
        return False
    if parent.type == "unary_expression" and parent.children and parent.children[0].type == "delete":
        return False
    if parent.type == "for_in_statement" and parent.child_by_field_name("left") == member:
        return False
    return True


def _stems(modules: frozenset[str]) -> frozenset[str]:
    """The last path segments a specifier of one of ``modules`` can end in:
    the file's name with and without its suffix, and an index file's
    directory."""
    found = set()
    for module in modules:
        path = Path(module)
        found.update({path.name, path.stem})
        if path.stem == "index":
            found.add(path.parent.name)
    return frozenset(found)


def _last_segment(specifier: str) -> str:
    return specifier.rstrip("/").rsplit("/", 1)[-1]


def _package_root(path: str) -> str | None:
    """The nearest directory above ``path`` holding a ``package.json``."""
    return _owner(os.path.dirname(os.path.realpath(path)))


def _owner(directory: str) -> str | None:
    """The nearest directory at or above ``directory`` holding a
    ``package.json``."""
    memo = source_index.run_memo("ts_chain_references.owners")
    if memo is not None and directory in memo:
        return memo[directory]
    found = None
    for candidate in (Path(directory), *Path(directory).parents):
        if (candidate / "package.json").is_file():
            found = str(candidate)
            break
    if memo is not None:
        memo[directory] = found
    return found


def _package_name(root: str) -> str | None:
    import json

    try:
        data = json.loads(Path(root, "package.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    name = data.get("name") if isinstance(data, dict) else None
    return name if isinstance(name, str) and name else None
