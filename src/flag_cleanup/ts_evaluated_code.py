"""Code a test builds from a string, when that string is fixed repository text.

``new Function(code)`` (and ``Function(code)``) runs whatever ``code`` holds,
so a load reader counts it as a load of anything. A test that runs a script
shipped inline in an HTML page does it this way:

    const html = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "../index.html"), "utf-8");
    const match = html.match(/<script id="boot">([\\s\\S]*?)<\\/script>/);
    new Function(match[1])();

:func:`evaluated_code` answers the text such a call runs when every step is
certain, and ``None`` otherwise. Its caller parses that text and judges it
with the same load reader as any script. What is read, by WHITELIST:

* the call takes exactly one argument (more would be parameter lists, whose
  defaults are code too), and ``Function`` is the global one (the file binds
  no such name and holds no ``with``);
* the argument is a string built only from literals, or ``m[1]`` where ``m``
  is a ``const`` bound to ``s.match(/<literal>([\\s\\S]*?)<literal>/)`` (no
  flags; the literals hold no regex syntax but an escaped ``/``), every other
  use of ``m`` is a test of it (``!m``, ``if (m)``) or another such read, and
  ``s`` is a ``const`` bound to ``readFileSync(<path>, "utf-8")``, with
  ``readFileSync`` imported by that name from ``fs``/``node:fs``;
* the path is built from this file's own location (``__dirname``,
  ``import.meta.dirname``, ``dirname(fileURLToPath(import.meta.url))``,
  ``__filename``) and literals by Node's ``path`` functions, and names a
  regular file inside the checkout;
* the file neither mocks ``fs`` nor spies on ``readFileSync``.

The capture is then computed as the regex engine computes it: the text
between the first occurrence of the opening literal and the first occurrence
of the closing one after it (a lazy class that matches every character can
stop nowhere else, and no later start can match when that one fails).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from tree_sitter import Node

from flag_cleanup import ts_mock_config, ts_scope, ts_syntax

#: Node's ``path`` and ``url`` modules, and the functions read from each.
_PATH_MODULES = frozenset({"path", "node:path"})
_URL_MODULES = frozenset({"url", "node:url"})
_FS_MODULES = frozenset({"fs", "node:fs"})
_PATH_FUNCTIONS = frozenset({"join", "resolve", "dirname"})
_ENCODINGS = frozenset({"utf-8", "utf8", "UTF-8", "UTF8"})

#: The one regex shape read: ``<literal>([\s\S]*?)<literal>``.
_CAPTURE = re.compile(r"^((?:[^\\.^$*+?()\[\]{}|/]|\\/)+)\(\[\\s\\S\]\*\?\)((?:[^\\.^$*+?()\[\]{}|/]|\\/)+)$")

#: A mock of ``fs`` or a spy on its ``readFileSync``, by text: what the
#: file reads is then whatever the mock answers.
_FS_MOCK = re.compile(
    r"""\b(?:mock|doMock|unstable_mockModule|setMock)\s*\(\s*['"`](?:node:)?fs(?:/promises)?['"`]"""
    r"""|\b(?:mock|doMock|unstable_mockModule|setMock)\s*\(\s*(?!['"`])"""
    r"""|readFileSync['"`]?\s*\)?\s*\.\s*mock|spyOn\s*\([^)]*['"`]readFileSync"""
)


def _text(node: Node) -> str:
    return node.text.decode("utf-8", "replace")


def _stripped(node: Node | None) -> Node | None:
    while node is not None and node.type in ("parenthesized_expression", "as_expression", "satisfies_expression", "non_null_expression"):
        node = next((c for c in node.named_children if c.type != "comment"), None)
    return node


def _arguments(call: Node) -> list[Node] | None:
    """The call's arguments, or ``None`` when one is spread."""
    found = [c for c in (call.child_by_field_name("arguments").named_children if call.child_by_field_name("arguments") else []) if c.type != "comment"]
    return None if any(a.type == "spread_element" for a in found) else found


def evaluated_code(callee: Node, root: Node, path: str | None) -> str | None:
    """The code ``callee`` (the identifier ``Function`` in ``new
    Function(x)`` or ``Function(x)``) runs, when it is provably fixed text
    (see the module docstring); ``None`` otherwise."""
    from flag_cleanup import ts_driven_clients as tdc

    parent = callee.parent
    if callee.type != "identifier" or _text(callee) != "Function" or parent is None:
        return None
    field = "constructor" if parent.type == "new_expression" else "function" if parent.type == "call_expression" else None
    if field is None or parent.child_by_field_name(field) != callee:
        return None
    if ts_scope.bindings(root, "Function") or any(n.type == "with_statement" for n in ts_syntax._walk(root)):
        return None
    arguments = _arguments(parent)
    if arguments is None or len(arguments) != 1:
        return None
    argument = _stripped(arguments[0])
    if argument is None:
        return None
    literal = tdc._folded(argument, root, None)
    if literal is not None:
        return literal
    if path is None or _FS_MOCK.search(_text(root)):
        return None
    return _captured(argument, root, path)


def _const_value(use: Node, root: Node) -> Node | None:
    """The value of the ``const`` declaration that binds ``use``'s name in
    its scope, when that is the only binding of the name there."""
    from flag_cleanup import ts_driven_clients as tdc

    binding = tdc._binding_in_scope(use, ts_scope.bindings(root, _text(use)))
    declarator = binding.parent if binding is not None else None
    declaration = declarator.parent if declarator is not None else None
    if (
        declarator is None or declarator.type != "variable_declarator"
        or declarator.child_by_field_name("name") != binding
        or declaration is None or declaration.type != "lexical_declaration"
        or not any(c.type == "const" for c in declaration.children)
    ):
        return None
    return _stripped(declarator.child_by_field_name("value"))


def _captured(argument: Node, root: Node, path: str) -> str | None:
    """``m[1]`` of a ``const m = s.match(/<a>([\\s\\S]*?)<b>/)`` over a file's text."""
    if argument.type != "subscript_expression":
        return None
    holder, index = _stripped(argument.child_by_field_name("object")), _stripped(argument.child_by_field_name("index"))
    if holder is None or holder.type != "identifier" or index is None or index.type != "number" or _text(index) != "1":
        return None
    call = _const_value(holder, root)
    if call is None or call.type != "call_expression" or not _only_read(holder, root):
        return None
    function = call.child_by_field_name("function")
    arguments = _arguments(call)
    if function is None or function.type != "member_expression" or arguments is None or len(arguments) != 1:
        return None
    method, subject = function.child_by_field_name("property"), _stripped(function.child_by_field_name("object"))
    if method is None or _text(method) != "match" or subject is None or subject.type != "identifier":
        return None
    bounds = _bounds(_stripped(arguments[0]))
    content = _read_file(_const_value(subject, root), root, path)
    if bounds is None or content is None:
        return None
    opening, closing = bounds
    start = content.find(opening)
    if start < 0:
        return None
    end = content.find(closing, start + len(opening))
    return None if end < 0 else content[start + len(opening) : end]


def _only_read(holder: Node, root: Node) -> bool:
    """Whether every use of ``holder``'s name in the file other than its
    declaration is a test of it (``!m``, ``if (m)``, ``m ? … : …``) or a read
    of a numbered element that writes nothing: a match array handed on, or
    written to, may hold any text by the time it runs."""
    from flag_cleanup.ts_table_importers import _written

    name = _text(holder)
    for node in ts_syntax._walk(root):
        if node.type not in ("identifier", "shorthand_property_identifier", "shorthand_property_identifier_pattern"):
            continue
        if _text(node) != name:
            continue
        parent = node.parent
        if node.type != "identifier" or parent is None:
            return False
        if parent.type == "variable_declarator" and parent.child_by_field_name("name") == node:
            continue
        outer = node
        while outer.parent is not None and outer.parent.type in ("parenthesized_expression", "non_null_expression"):
            outer = outer.parent
        above = outer.parent
        if above is None:
            return False
        if above.type == "subscript_expression" and above.child_by_field_name("object") == outer:
            index = _stripped(above.child_by_field_name("index"))
            if index is None or index.type != "number" or _written(above):
                return False
            grand = above.parent
            if grand is not None and grand.type in ("call_expression", "member_expression", "subscript_expression"):
                if grand.child_by_field_name("function") == above or grand.child_by_field_name("object") == above:
                    return False  # `m[1].replace(…)` is still text; `m[1].x = …` and calls on it are not read here
            continue
        if above.type == "unary_expression" and _text(above).startswith("!"):
            continue
        if above.type in ("if_statement", "ternary_expression", "while_statement") and above.child_by_field_name("condition") == outer:
            continue
        if above.type == "parenthesized_expression" and above.parent is not None and above.parent.type in ("if_statement", "while_statement"):
            continue
        return False
    return True


def _bounds(regex: Node | None) -> tuple[str, str] | None:
    """The opening and closing literals of ``/<a>([\\s\\S]*?)<b>/``."""
    if regex is None or regex.type != "regex" or regex.child_by_field_name("flags") is not None:
        return None
    pattern = regex.child_by_field_name("pattern")
    found = _CAPTURE.match(_text(pattern)) if pattern is not None else None
    if found is None:
        return None
    return found.group(1).replace("\\/", "/"), found.group(2).replace("\\/", "/")


def _read_file(call: Node | None, root: Node, path: str) -> str | None:
    """The text ``readFileSync(<path>, "utf-8")`` reads, when the path is
    this file's own location joined with literals and names a regular file
    inside the checkout."""
    from flag_cleanup import source_index

    if call is None or call.type != "call_expression":
        return None
    function = _stripped(call.child_by_field_name("function"))
    arguments = _arguments(call)
    if function is None or function.type != "identifier" or arguments is None or len(arguments) != 2:
        return None
    if _imported(root, function, _FS_MODULES) != "readFileSync":
        return None
    if ts_mock_config.plain_string(arguments[1]) not in _ENCODINGS:
        return None
    target = _path(arguments[0], root, path, 0)
    if target is None or not os.path.isabs(target):
        return None
    checkout = Path(source_index.checkout_root(os.path.dirname(os.path.abspath(path)))).resolve()
    try:
        real = Path(target).resolve()
        if not real.is_relative_to(checkout) or not real.is_file():
            return None
        return real.read_bytes().decode("utf-8")  # as Node decodes it: no newline translation
    except (OSError, UnicodeDecodeError, RuntimeError):
        return None


def _imported(root: Node, use: Node, modules: frozenset[str]) -> str | None:
    """The name ``use`` was imported by, when its only binding is a top-level
    named import from one of ``modules`` (``import { join } from "path"``,
    an alias read by the name it imports)."""
    bound = ts_scope.bindings(root, _text(use))
    if len(bound) != 1:
        return None
    specifier = bound[0].parent
    if specifier is None or specifier.type != "import_specifier":
        return None
    statement = specifier.parent
    while statement is not None and statement.type != "import_statement":
        statement = statement.parent
    if statement is None or statement.parent is None or statement.parent.type != "program":
        return None
    if any(c.type == "type" for c in statement.children) or any(c.type == "type" for c in specifier.children):
        return None
    if ts_mock_config.plain_string(statement.child_by_field_name("source")) not in modules:
        return None
    name = specifier.child_by_field_name("name")
    return _text(name) if name is not None else None


def _path(node: Node | None, root: Node, path: str, depth: int) -> str | None:
    """The path ``node`` builds: a string, this file's own location
    (``__filename``, ``__dirname``, ``import.meta.dirname``,
    ``fileURLToPath(import.meta.url)``), ``join``/``resolve``/``dirname``
    imported by name from ``path`` of such parts, or a ``const`` bound to
    one. ``None`` for anything else."""
    from flag_cleanup import ts_driven_clients as tdc
    from flag_cleanup.ts_table_importers import _own_directory

    node = _stripped(node)
    if node is None or depth > 8:
        return None
    literal = ts_mock_config.plain_string(node)
    if literal is not None:
        return literal
    here = os.path.abspath(path)
    if node.type == "identifier":
        name = _text(node)
        if name == "__dirname":
            return os.path.dirname(here) if "__dirname" in _own_directory(root) else None
        if name == "__filename":
            return here if tdc._names_this_file(node, root) else None
        return _path(_const_value(node, root), root, path, depth + 1)
    if node.type == "member_expression":
        obj, prop = _stripped(node.child_by_field_name("object")), node.child_by_field_name("property")
        if obj is not None and obj.type == "meta_property" and prop is not None and _text(prop) == "dirname":
            return os.path.dirname(here) if "import.meta.dirname" in _own_directory(root) else None
        return None
    if node.type != "call_expression":
        return None
    function = _stripped(node.child_by_field_name("function"))
    arguments = _arguments(node)
    if function is None or function.type != "identifier" or not arguments:
        return None
    if _imported(root, function, _URL_MODULES) == "fileURLToPath":
        return here if len(arguments) == 1 and tdc._names_this_file(arguments[0], root) and _is_meta_url(arguments[0]) else None
    kind = _imported(root, function, _PATH_MODULES)
    if kind not in _PATH_FUNCTIONS:
        return None
    parts = [_path(a, root, path, depth + 1) for a in arguments]
    if any(p is None for p in parts):
        return None
    if kind == "dirname":
        return os.path.dirname(parts[0]) if len(parts) == 1 and os.path.isabs(parts[0]) else None  # type: ignore[arg-type]
    if kind == "join":
        joined = os.path.normpath(os.path.join(*parts))  # type: ignore[arg-type]
        return joined if os.path.isabs(parts[0]) else None  # type: ignore[arg-type]
    absolute = next((i for i in range(len(parts) - 1, -1, -1) if os.path.isabs(parts[i])), None)  # type: ignore[arg-type]
    return None if absolute is None else os.path.normpath(os.path.join(*parts[absolute:]))  # type: ignore[arg-type]


def _is_meta_url(node: Node) -> bool:
    """``import.meta.url`` itself (``fileURLToPath`` of ``__filename`` is no URL)."""
    node = _stripped(node)
    return node is not None and node.type == "member_expression" and _text(node).replace(" ", "") == "import.meta.url"


def loads_nothing(code: str) -> bool:
    """Whether ``code``, run as a function body, parses and the load reader
    finds no load in it, nor any doubt."""
    from flag_cleanup import ts_driven_clients as tdc

    tree = ts_scope.parse(code, "evaluated.js")
    if tree.has_error:
        return False
    found, unknown = tdc._known_loads(tree)
    return not found and not unknown
