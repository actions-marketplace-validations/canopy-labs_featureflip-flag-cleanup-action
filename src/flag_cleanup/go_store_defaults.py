"""Go: tests that may read an in-memory flag store's answer for a flag they never set.

An in-memory store (:mod:`flag_cleanup.go_stores`) answers ``false`` for a flag no
test wrote. When the removal keeps ``true``, a test that builds the store and never
sets the flag ran the REMOVED branch before the removal and runs the kept one after
it; if it asserted what the removed branch did, it now fails. Which tests reach a
read of the flag cannot be told without following the store through the program, so
this is DISCLOSED, never refused: the pull request names each test package that may.

A test package (a directory with ``_test.go`` files) whose imports, directly or
through others of the checkout (its own package included), reach a read of the flag
the run folded is named UNLESS it is proven not to read the unset answer:

* no production code it reaches mentions the store type but as a pointer (``*T``) or
  calls one of the store package's constructors (a function returning ``T`` or
  ``*T``): any such mention may build a store no test sets; and
* every mention of the store type in its test files is either a pointer type
  (``*pkg.T``, which builds nothing) or a construction proven set: ``&pkg.T{…}``,
  ``pkg.T{…}`` or a constructor call, bound by ``x := …`` / ``x = …`` as a TOP-LEVEL
  statement of a function (not inside an ``if``, ``for``, function literal or
  ``t.Run``), whose very next statement is ``x.<setter>(<flag>, <fallback id>, true)``
  with the store's fallback id constant (the one its loader reads when the asked id
  has no entry).

Anything else is a build the proof cannot follow, and names the package: an alias of
the type, a type argument, a value field, ``var x pkg.T``, ``new(pkg.T)``, a store
read before it is set, a pin under a condition, one store of two set. Over-reporting
is the price of a caveat that never misses: a package can be named that never reads
the flag; none that might is left out.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

from flag_cleanup import go_module, source_index, syntax

#: ``test_doubles`` kind: a test package that may read the store's unset answer.
UNSET_DEFAULT = "unset default"

_FUNCTIONS = ("function_declaration", "method_declaration")


def _imports(text: str) -> list[tuple[str | None, str]] | None:
    """``(alias, path)`` for each import spec of the file, read off the syntax tree
    (any spacing, comments, grouping or string form); ``None`` when the file does not
    parse, so its imports are unknown."""
    root = syntax._parse(text, "go")
    if root.has_error:
        return None
    found: list[tuple[str | None, str]] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "import_spec":
            path = node.child_by_field_name("path")
            if path is None or path.type not in ("interpreted_string_literal", "raw_string_literal"):
                return None
            name = node.child_by_field_name("name")
            found.append((None if name is None else name.text.decode("utf-8"), path.text.decode("utf-8")[1:-1]))
        elif node.type in ("source_file", "import_declaration", "import_spec_list"):
            stack.extend(node.named_children)
    return found


def _uncommented(text: str) -> str:
    """``text`` with every comment blanked to spaces (line breaks kept), so a mention
    or an import split by a comment (``flags./* c */Memory``) reads as one; the code's
    structure, and every byte offset, are unchanged."""
    root = syntax._parse(text, "go")
    data = bytearray(text.encode("utf-8"))
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "comment":
            for i in range(node.start_byte, node.end_byte):
                if data[i] not in (0x0A, 0x0D):
                    data[i] = 0x20
            continue
        stack.extend(node.children)
    return data.decode("utf-8")


def exposed(
    repo_dir: str,
    stores: Iterable[tuple[str, str, str]],
    setters: Iterable[str],
    reader_paths: Iterable[str],
    key_spellings: Iterable[str],
    originals: dict[str, str] | None = None,
) -> list[str]:
    """The test packages (directories, relative to ``repo_dir``) that may read a
    registered store's unset answer for the flag (see the module docstring).
    ``originals`` holds the text each file had before the run, by path: the run
    drops the very pins this looks for."""
    stores = list(stores)
    if not stores:
        return []
    stop = Path(source_index.checkout_root(repo_dir))
    files = [f for f in source_index.files(repo_dir, {".go"})]
    before = {str(Path(p).resolve()): t for p, t in (originals or {}).items()}
    texts: dict[Path, str] = {}
    for f in files:
        if f.resolved in before:
            texts[f.path] = _uncommented(before[f.resolved])
            continue
        try:
            texts[f.path] = _uncommented(f.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            continue
    modules: dict[Path, go_module.Module | None] = {}
    targets: dict[tuple[Path, str], set[Path] | None] = {}

    def resolve(directory: Path, path: str) -> set[Path] | None:
        if directory not in modules:
            modules[directory] = go_module.module_of(directory, stop)
        module = modules[directory]
        if module is None:
            return set()
        key = (module.root, path)
        if key not in targets:
            targets[key] = go_module.may_read(path, module, stop)
        return targets[key]

    every_dir = {p.parent.resolve() for p in texts}
    imports: dict[Path, set[Path]] = {}
    test_imports: dict[Path, set[Path]] = {}
    file_imports: dict[Path, list[tuple[str | None, str, set[Path]]]] = {}
    unknown: set[Path] = set()
    for path, text in texts.items():
        directory = path.parent.resolve()
        rows = []
        specs = _imports(text)
        if specs is None:  # unparsed: it may import, and build a store in, anything
            unknown.add(path)
            rows.append((None, "", set(every_dir)))
        for alias, imported in specs or ():
            found = resolve(directory, imported)
            dirs = every_dir if found is None else {d for d in found if d in every_dir}
            rows.append((alias, imported, dirs))
        file_imports[path] = rows
        bucket = test_imports if path.name.endswith("_test.go") else imports
        bucket.setdefault(directory, set()).update(d for _, _, ds in rows for d in ds)

    readers = {Path(p).resolve().parent for p in reader_paths}
    spellings = [s for s in key_spellings if s]
    setter_names = sorted(set(setters))
    importers: dict[Path, set[Path]] = {}
    for directory, targets_of in imports.items():
        for target in targets_of:
            importers.setdefault(target, set()).add(directory)

    def reaching(goal: set[Path]) -> set[Path]:
        """Every directory whose non-test imports reach one of ``goal`` (``goal``
        included): one walk back over the import graph, not one per package."""
        seen = set(goal)
        stack = list(goal)
        while stack:
            for importer in importers.get(stack.pop(), ()):
                if importer not in seen:
                    seen.add(importer)
                    stack.append(importer)
        return seen

    read = reaching(readers)
    named: set[Path] = set()
    for directory_text, clause, owner in stores:
        store_dir = Path(directory_text).resolve()
        fallback = _fallback_ids(texts, store_dir)
        constructors = _constructors(texts, store_dir, owner)
        produced: set[Path] = set()
        mentions: dict[Path, list[Path]] = {}
        for path, text in texts.items():
            directory = path.parent.resolve()
            if path in unknown:
                if path.name.endswith("_test.go"):
                    mentions.setdefault(directory, []).append(path)
                else:
                    produced.add(directory)
                continue
            qualifiers, bare = _names(file_imports[path], store_dir, directory)
            if not _mention(qualifiers, bare, owner, constructors).search(text):
                continue
            if path.name.endswith("_test.go"):
                mentions.setdefault(directory, []).append(path)
            elif _production_builds(text, qualifiers, bare, owner, constructors, directory == store_dir):
                produced.add(directory)
        built = reaching(produced)
        for directory in test_imports:
            starts = {directory} | test_imports[directory]
            if not starts & read:
                continue
            if starts & built:
                named.add(directory)
                continue
            for path in mentions.get(directory, ()):
                if path in unknown:
                    named.add(directory)
                    break
                qualifiers, bare = _names(file_imports[path], store_dir, directory)
                if not _every_build_set(
                    texts[path], qualifiers, bare, owner, constructors, setter_names, spellings, fallback
                ):
                    named.add(directory)
                    break
    root = Path(repo_dir).resolve()
    return sorted(_relative(d, root) for d in named)


def _relative(directory: Path, root: Path) -> str:
    try:
        return directory.relative_to(root).as_posix() or "."
    except ValueError:
        return directory.as_posix()


def _fallback_ids(texts: dict[Path, str], store_dir: Path) -> set[str]:
    """The constants the store's loader reads under when the asked id has no entry."""
    own = {p: t for p, t in texts.items() if p.parent.resolve() == store_dir and not p.name.endswith("_test.go")}
    names = {m.group(1) for t in own.values() for m in re.finditer(r"\.Load\(\s*([A-Za-z_]\w*)\s*\+", t)}
    return {
        n for n in names
        if any(re.search(rf'(?m)^\s*(?:const\s+)?{re.escape(n)}\s*(?:[\w.]+\s*)?=\s*["`]', t) for t in own.values())
    }


def _names(rows: list[tuple[str | None, str, set[Path]]], store_dir: Path, directory: Path) -> tuple[list[str], bool]:
    """The qualifiers a file names the store's package by, and whether it names its
    types bare (the package itself, or a dot import)."""
    qualifiers = [
        alias or imported.rsplit("/", 1)[-1]
        for alias, imported, dirs in rows
        if store_dir in dirs and alias not in ("_", ".")
    ]
    bare = directory == store_dir or any(alias == "." for alias, _, dirs in rows if store_dir in dirs)
    return qualifiers, bare


def _mention(qualifiers: list[str], bare: bool, owner: str, constructors: set[str]) -> re.Pattern[str]:
    """A mention of the store type, or of one of its constructors."""
    words = "|".join(re.escape(w) for w in sorted({owner, *constructors}))
    names = [rf"\b{re.escape(q)}\s*\.\s*(?:{words})\b" for q in qualifiers]
    if bare:
        names.append(rf"(?<![\w.])(?:{words})\b")
    return re.compile("|".join(names) if names else r"(?!x)x")


def _constructors(texts: dict[Path, str], store_dir: Path, owner: str) -> set[str]:
    """Functions of the store's package (outside its tests) returning ``T`` or ``*T``."""
    found: set[str] = set()
    for path, text in texts.items():
        if path.parent.resolve() != store_dir or path.name.endswith("_test.go") or owner not in text:
            continue
        for node in syntax._parse(text, "go").named_children:
            if node.type != "function_declaration":
                continue
            result = node.child_by_field_name("result")
            if result is not None and "".join(result.text.decode("utf-8").split()) in (owner, f"*{owner}"):
                name = node.child_by_field_name("name")
                if name is not None:
                    found.add(name.text.decode("utf-8"))
    return found


def _pointer_type(text: str, start: int) -> bool:
    """The mention at ``start`` is the element of a pointer type, ``*pkg.T``."""
    return text[:start].rstrip().endswith("*") and not text[:start].rstrip().endswith("&*")


def _production_builds(
    text: str, qualifiers: list[str], bare: bool, owner: str, constructors: set[str], own_package: bool
) -> bool:
    """Whether production code may build the store: any mention but a pointer type,
    or, in the store's own package, a composite literal or ``new`` of the type outside
    its constructors (its type and method declarations mention it without building)."""
    if not own_package:
        return any(not _pointer_type(text, m.start()) for m in _mention(qualifiers, bare, owner, constructors).finditer(text))
    root = syntax._parse(text, "go")
    data = text.encode("utf-8")
    kept = data
    for node in root.named_children:
        name = node.child_by_field_name("name") if node.type == "function_declaration" else None
        if name is not None and name.text.decode("utf-8") in constructors:
            kept = kept[: node.start_byte] + b" " * (node.end_byte - node.start_byte) + kept[node.end_byte :]
    body = kept.decode("utf-8", errors="replace")
    word = re.escape(owner)
    return bool(re.search(rf"(?<![\w.]){word}\s*\{{[^}}]|&\s*{word}\s*\{{|\bnew\(\s*{word}\s*\)|(?<![\w.]){word}\s*\{{\}}", body))


def _every_build_set(
    text: str,
    qualifiers: list[str],
    bare: bool,
    owner: str,
    constructors: set[str],
    setters: list[str],
    spellings: list[str],
    fallback: set[str],
) -> bool:
    """Whether every mention of the store type in the test file ``text`` is a pointer
    type or a construction proven set (see the module docstring)."""
    found = list(_mention(qualifiers, bare, owner, constructors).finditer(text))
    if not found:
        return True
    if not setters or not spellings or not fallback:
        return False
    root = syntax._parse(text, "go")
    data = text.encode("utf-8")
    for match in found:
        start = len(text[: match.start()].encode("utf-8"))
        name = match.group(0).rsplit(".", 1)[-1].strip()
        if name == owner and _pointer_type(text, match.start()):
            continue
        node = root.descendant_for_byte_range(start, start + len(match.group(0).encode("utf-8")))
        construction = _construction(node, owner, name)
        if construction is None or not _bound_then_set(construction, data, setters, spellings, fallback):
            return False
    return True


def _construction(node, owner: str, name: str):
    """The expression a mention builds the store with: ``pkg.T{…}`` (or ``&`` of it)
    or a constructor call; ``None`` for any other mention."""
    while node is not None and node.type not in ("composite_literal", "call_expression"):
        if node.type not in ("qualified_type", "type_identifier", "selector_expression", "identifier",
                             "field_identifier", "package_identifier"):
            return None
        node = node.parent
    if node is None:
        return None
    if node.type == "composite_literal":
        if name != owner:
            return None
        parent = node.parent
        if parent is not None and parent.type == "unary_expression" and parent.text.decode("utf-8").lstrip().startswith("&"):
            return parent
        return node
    if name == owner:
        return None
    return node


def _bound_then_set(expression, data: bytes, setters: list[str], spellings: list[str], fallback: set[str]) -> bool:
    """``x := <expression>`` (or ``=``) as a top-level statement of a function, whose
    next statement is ``x.<setter>(<flag>, <fallback id>, true)``."""
    values = expression.parent
    statement = values.parent if values is not None else None
    if values is None or statement is None or values.type != "expression_list":
        return False
    if statement.type not in ("short_var_declaration", "assignment_statement"):
        return False
    if statement.child_by_field_name("right") is None or statement.child_by_field_name("right").id != values.id:
        return False
    if len([c for c in values.named_children if c.type != "comment"]) != 1:
        return False
    left = [c for c in statement.child_by_field_name("left").named_children if c.type != "comment"]
    if len(left) != 1 or left[0].type != "identifier":
        return False
    local = left[0].text.decode("utf-8")
    holder = statement.parent
    block = holder.parent if holder is not None else None
    function = block.parent if block is not None else None
    if holder is None or holder.type != "statement_list" or block is None or block.type != "block":
        return False
    if function is None or function.type not in _FUNCTIONS:
        return False
    after = statement.next_named_sibling
    while after is not None and after.type == "comment":
        after = after.next_named_sibling
    call = after.named_children[0] if after is not None and after.type == "expression_statement" and after.named_children else None
    if call is None or call.type != "call_expression":
        return False
    callee = call.child_by_field_name("function")
    arguments = call.child_by_field_name("arguments")
    if callee is None or arguments is None or callee.type != "selector_expression":
        return False
    operand, field = callee.child_by_field_name("operand"), callee.child_by_field_name("field")
    if operand is None or field is None or operand.text.decode("utf-8") != local:
        return False
    if field.text.decode("utf-8") not in setters:
        return False
    args = ["".join(a.text.decode("utf-8").split()) for a in arguments.named_children if a.type != "comment"]

    def spells(arg: str, names: Iterable[str]) -> bool:
        return any(arg == n or arg.endswith("." + n) or arg == f'"{n}"' for n in names)

    return (
        len(args) == 3
        and args.count("true") == 1
        and any(spells(a, spellings) for a in args if a != "true")
        and any(spells(a, fallback) for a in args if a != "true")
    )
