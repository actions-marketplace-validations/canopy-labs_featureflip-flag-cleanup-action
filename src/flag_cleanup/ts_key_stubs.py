"""A test double of a flag accessor that answers by key refuses the flag.

``jest.mock('./flags', () => ({ isEnabled: (name) => mock(name) }))`` followed by
``mock.mockImplementation((n) => n === 'flag')`` names the flag in a predicate.
The fold of the production read leaves that stub and its test alone, so the
tests run a branch that no longer exists and fail, and no other pass sees it.

Resolving such a stub (evaluating the predicate, deleting the tests it
describes, rewriting what stays) needs the order jest runs hooks and tests in,
a model of its config, and every way a test file can spell a test, and each
review round found another shape that left a failing test behind. So this
module does not resolve anything. A test file is a CANDIDATE when it spells the
key and mocks a module the accessor comes from; a candidate that holds any stub
call on a mock, or the key inside a module-mock factory, refuses the flag with
the file and line. The tests need that flag taken out by hand first.

A file that stubs the accessor with ``vi.mocked(f)`` or ``jest.spyOn(m, 'f')``
and spells the key refuses the same way, candidate or not.
"""

from __future__ import annotations

import os
import re

from tree_sitter import Node

from flag_cleanup import mock_stubs

#: Calls that set what a mock answers.
_STUBS = frozenset(
    {
        "mockImplementation",
        "mockImplementationOnce",
        "mockReturnValue",
        "mockReturnValueOnce",
        "mockResolvedValue",
        "mockResolvedValueOnce",
        "mockRejectedValue",
        "mockRejectedValueOnce",
        "mockReturnThis",
    }
)
_SUFFIXES = (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".mts", ".cts")


def _text(node: Node) -> str:
    return node.text.decode("utf-8", "replace")


def _walk(node: Node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children))


def _line(node: Node) -> int:
    return node.start_point[0] + 1


def _string(node: Node | None) -> str | None:
    if node is None:
        return None
    if node.type == "string":
        return mock_stubs._plain_string(node)
    if node.type == "template_string" and not any(c.type == "template_substitution" for c in node.children):
        return _text(node)[1:-1]
    return None


def _spells(node: Node, key: str) -> bool:
    if node.type == "string":
        return _string(node) == key
    return node.type == "template_string" and key in _text(node)


def _spelled_nodes(root: Node, key: str) -> list[Node]:
    return [n for n in _walk(root) if n.type in ("string", "template_string") and _spells(n, key)]


def _module_mocks(root: Node) -> list[tuple[Node, str | None]]:
    found = []
    for node in _walk(root):
        if node.type == "call_expression" and mock_stubs.ts_callee(node) in mock_stubs.TS_MODULE_MOCKS:
            arguments = mock_stubs.ts_arguments(node)
            found.append((node, mock_stubs.ts_module_specifier(arguments[0]) if arguments else None))
    return found


def _accessor_imports(root: Node, accessors: tuple[str, ...]) -> set[str]:
    """The module specifiers the file imports an accessor from."""
    sources: set[str] = set()
    for node in _walk(root):
        if node.type != "import_statement":
            continue
        named = any(
            c.type == "identifier" and _text(c) in accessors
            for c in _walk(node)
            if c.parent is not None and c.parent.type == "import_specifier"
        )
        if named and (spec := _string(node.child_by_field_name("source"))) is not None:
            sources.add(spec)
    return sources


#: What a JavaScript extension written in a specifier stands for: the
#: TypeScript source (or declarations) it compiles from, beside itself.
_WRITTEN = {
    ".js": (".ts", ".tsx", ".d.ts"),
    ".jsx": (".tsx",),
    ".mjs": (".mts", ".d.mts"),
    ".cjs": (".cts", ".d.cts"),
}
_DECLARATIONS = (".d.ts", ".d.mts", ".d.cts")
#: Re-export hops followed from a mocked module before giving up ("may").
_HOPS = 16


def _primary_files(base: str) -> list[str]:
    """The files a relative specifier resolving to ``base`` names under some
    resolver: the name as written, the name with any extension tried after
    it, a written JavaScript extension standing for its TypeScript source
    (``./env.js`` is ``env.ts``, ``./x.mjs`` is ``x.mts``), and a directory's
    ``index``."""
    directory, name = os.path.split(base)
    stem, extension = os.path.splitext(name)
    tries = [
        base,
        *(base + suffix for suffix in (*_SUFFIXES, *_DECLARATIONS)),
        *(os.path.join(directory, stem + suffix) for suffix in _WRITTEN.get(extension, ())),
        *(os.path.join(base, "index" + suffix) for suffix in (*_SUFFIXES, *_DECLARATIONS)),
    ]
    return sorted({t for t in tries if os.path.isfile(t)})


def _variant_files(base: str) -> list[str]:
    """``<stem>.<x>.<ext>`` files beside ``base`` that a bundler may pick
    instead (``env.ios.ts``, ``flags.native.js``): more files that may be
    the module, never the only ground for clearing it."""
    directory, name = os.path.split(base)
    stem, extension = os.path.splitext(name)
    stems = {name} | ({stem} if extension in _SUFFIXES else set())
    try:
        listing = os.listdir(directory or ".")
    except OSError:
        return []
    return sorted(
        os.path.join(directory, entry)
        for entry in listing
        for s in stems
        if entry.startswith(s + ".") and entry.endswith(_SUFFIXES) and os.path.isfile(os.path.join(directory, entry))
    )


#: Assignments that make a CommonJS module re-export what it requires.
_COMMONJS_EXPORT = re.compile(r"(?<![\w$.])(?:module\s*\.\s*exports|exports)\b")


def _exported_import(node: Node, imports: dict[str, str]) -> bool:
    """Whether ``node`` is an imported name handed on whole by an export."""
    if _text(node) not in imports:
        return False
    if node.type == "shorthand_property_identifier":
        return True
    return node.type == "identifier" and _handed_on(node)


def _handed_on(name: Node) -> bool:
    """Whether an imported name in an export is the exported value itself
    (``export { a }``, ``export default a``, ``export const x = a``, ``{ a }``,
    ``module.exports = a``, through parentheses and casts), not an operand of a
    call or a member read made in it."""
    node = name
    parent = node.parent
    while parent is not None and parent.type in (
        "parenthesized_expression", "as_expression", "satisfies_expression", "non_null_expression"
    ):
        node, parent = parent, parent.parent
    if parent is None:
        return False
    if parent.type in ("export_specifier", "export_statement", "shorthand_property_identifier", "spread_element"):
        return True
    if parent.type == "variable_declarator":
        return parent.child_by_field_name("value") == node
    if parent.type == "pair":
        return parent.child_by_field_name("value") == node
    if parent.type == "assignment_expression":
        return parent.child_by_field_name("right") == node
    if parent.type in ("array", "object"):
        return True
    return False


def _reexported(path: str, text: str) -> list[str] | None:
    """The specifiers ``path`` re-exports from: ``export … from``, ``export *
    from``, a local ``export { x }`` or ``export default x`` of an imported
    binding, and any ``require`` in a statement writing ``module.exports`` or
    ``exports``. ``None`` when one cannot be read (a computed specifier, a
    parse error)."""
    from flag_cleanup import ts_scope

    root = ts_scope.parse(text, path)
    if root.has_error:
        return None
    imports: dict[str, str] = {}
    for node in root.named_children:
        if node.type == "import_statement":
            spec = _string(node.child_by_field_name("source"))
            if spec is None:
                return None
            for n in _walk(node):
                if n.type == "identifier" and n.parent is not None and n.parent.type in (
                    "import_specifier", "import_clause", "namespace_import"
                ):
                    imports[_text(n)] = spec
    found: list[str] = []
    for node in root.named_children:
        if node.type == "export_statement":
            source = node.child_by_field_name("source")
            if source is not None:
                spec = _string(source)
                if spec is None:
                    return None
                found.append(spec)
                continue
            for n in _walk(node):
                if _exported_import(n, imports):
                    found.append(imports[_text(n)])
        elif node.type == "expression_statement" and _COMMONJS_EXPORT.search(_text(node)):
            for n in _walk(node):
                if n.type == "call_expression" and _text(n.child_by_field_name("function") or n) in ("require", "import"):
                    args = mock_stubs.ts_arguments(n)
                    spec = _string(args[0]) if args else None
                    if spec is None:
                        return None
                    found.append(spec)
                elif _exported_import(n, imports):
                    found.append(imports[_text(n)])
        elif node.type == "lexical_declaration" and "require" in _text(node):
            # `const f = require('./flags'); module.exports = f` is followed
            # whole: every relative `require` of the file is a load it may hand on.
            for n in _walk(node):
                if n.type == "call_expression" and _text(n.child_by_field_name("function") or n) == "require":
                    args = mock_stubs.ts_arguments(n)
                    spec = _string(args[0]) if args else None
                    if spec is None:
                        return None
                    found.append(spec)
    return found


def _resolves_to_accessor(spec: str, path: str | None, accessors: tuple[str, ...]) -> bool:
    """Whether a relative specifier may name a module through which an
    accessor is reached. It is cleared only when a file it names exists
    (:func:`_primary_files`), and no such file, no bundler variant of it
    (:func:`_variant_files`) and nothing any of them re-exports, followed
    through further re-exports, mentions an accessor. A file that cannot be
    read or parsed, a re-export of a package or of a computed specifier, a
    directory with a ``package.json`` or more than :data:`_HOPS` re-export hops
    all count as "may"."""
    if path is None or not spec.startswith("."):
        return False
    base = os.path.normpath(os.path.join(os.path.dirname(path), spec))
    if os.path.isfile(os.path.join(base, "package.json")):
        return True
    primary = _primary_files(base)
    if not primary:
        return True
    pending = [(f, 0) for f in (*primary, *_variant_files(base))]
    seen: set[str] = set()
    while pending:
        file, hops = pending.pop()
        real = os.path.realpath(file)
        if real in seen:
            continue
        seen.add(real)
        try:
            text = open(file, encoding="utf-8").read()
        except (OSError, UnicodeDecodeError):
            return True
        if any(name in text for name in accessors):
            return True
        if file.endswith(_SUFFIXES):
            loads = _reexported(file, text)
            if loads is None:
                return True
            for load in loads:
                if not load.startswith(".") or hops >= _HOPS:
                    return True
                target = os.path.normpath(os.path.join(os.path.dirname(file), load))
                if os.path.isfile(os.path.join(target, "package.json")):
                    return True
                found = _primary_files(target)
                if not found:
                    return True
                pending += [(f, hops + 1) for f in (*found, *_variant_files(target))]
    return False


def _is_candidate(root: Node, accessors: tuple[str, ...], key: str, path: str | None) -> bool:
    if not _spelled_nodes(root, key):
        return False
    imported = _accessor_imports(root, accessors)
    for _, spec in _module_mocks(root):
        if spec is None:
            if imported:
                return True
        elif spec in imported or _resolves_to_accessor(spec, path, accessors):
            return True
    return False


def _stubs_of_the_accessor(root: Node, accessors: tuple[str, ...], key: str) -> list[str]:
    """`vi.mocked(f)` / `jest.mocked(f)` and `spyOn(m, 'f')` of an accessor in a
    file that spells the key: a stub, whichever module mock stands behind it."""
    if not _spelled_nodes(root, key):
        return []
    problems = []
    for node in _walk(root):
        if node.type not in ("identifier", "property_identifier", "string"):
            continue
        name = _string(node) if node.type == "string" else _text(node)
        if name not in accessors:
            continue
        arguments = node.parent
        call = arguments.parent if arguments is not None and arguments.type == "arguments" else None
        if call is None or call.type != "call_expression":
            continue
        callee = "".join(_text(call.child_by_field_name("function")).split())
        position = [c.id for c in arguments.named_children if c.type != "comment"].index(node.id) if node.id in [
            c.id for c in arguments.named_children
        ] else -1
        if (node.type != "string" and callee in ("vi.mocked", "jest.mocked", "mocked")) or (
            node.type == "string" and callee.endswith("spyOn") and position == 1
        ):
            problems.append(f"line {_line(node)}: `{name}` is stubbed")
    return problems


def refusals(
    source: str, language: str, flag_key: str, accessors: tuple[str, ...], path: str | None = None
) -> list[str]:
    """Where ``source`` answers the accessor by key, as ``line N: <what>``
    strings; empty when the file is not about the flag or stubs nothing."""
    if language not in ("ts", "tsx", "js") or flag_key not in source:
        return []
    root = mock_stubs._PROFILES[language].parse(source, language)
    problems = _stubs_of_the_accessor(root, accessors, flag_key)
    if not _is_candidate(root, accessors, flag_key, path):
        return problems
    for node in _walk(root):
        if node.type != "call_expression":
            continue
        callee = node.child_by_field_name("function")
        if callee is not None and callee.type == "member_expression":
            method = callee.child_by_field_name("property")
            if method is not None and _text(method) in _STUBS:
                problems.append(f"line {_line(node)}: a stub (`{_text(method)}`) in a file that mocks the accessor")
    for call, _ in _module_mocks(root):
        for node in _spelled_nodes(call, flag_key):
            problems.append(f"line {_line(node)}: the key is spelled inside a module mock of the accessor")
    return problems
