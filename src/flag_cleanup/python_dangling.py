"""Code a Python fold leaves after an unconditional ``return``, ``raise``, ``continue``
or ``break`` that reads a name only the removed code bound.

Folding ``if not <read>: return`` (or ``continue``) to a bare jump leaves the statements after it in
the block. They are unreachable, so the run's own clean-up of stranded locals
deletes the assignments they were the only readers of, and the tail is left reading
a name nothing binds any more. CPython does not mind, a linter does (pyflakes
``F821``), and a customer's lint step would fail on code the run wrote.

:func:`count` asks how many such names a source has; a run is refused when the
result has more than the source it started from.
"""

from __future__ import annotations

import ast
import builtins

from flag_cleanup import python_view

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_TYPE_PARAMS = tuple(t for t in (getattr(ast, n, None) for n in ("TypeVar", "ParamSpec", "TypeVarTuple")) if t)
_TYPE_ALIAS = getattr(ast, "TypeAlias", None)
_JUMPS = (ast.Return, ast.Raise, ast.Continue, ast.Break)
_BUILTINS = frozenset(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__", "__class__"}


def _is_module_dunder(name: str) -> bool:
    """``__all__``, ``__path__``, ``__loader__`` ...: the import system binds them, not the source."""
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def count(source: str) -> int:
    """How many (function, name) pairs have an unreachable tail reading a name that is bound nowhere visible."""
    try:
        tree = python_view.parse(source)
    except (SyntaxError, ValueError):
        return 0
    nodes = list(ast.walk(tree))
    # A star import can bind any name: nothing in the module can be called undefined.
    if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in nodes):
        return 0
    module_names = _bound_names(tree, descend_functions=False) | {
        # `global X` in any function binds X at module level once that function runs.
        name for n in nodes if isinstance(n, ast.Global) for name in n.names
    }
    total = 0
    stack: list[tuple[ast.AST, frozenset[str]]] = [(tree, frozenset())]
    while stack:
        node, outer = stack.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, _FUNCTIONS):
                own = _bound_names(child, descend_functions=False) | _parameters(child)
                visible = outer | own
                total += _dangling(child, visible | module_names)
                stack.append((child, visible))
            else:
                stack.append((child, outer))
    return total


def _dangling(function: ast.AST, visible: frozenset[str]) -> int:
    names: set[str] = set()
    for block in _blocks(function):
        for index, statement in enumerate(block):
            if isinstance(statement, _JUMPS):
                tail = block[index + 1 :]
                local = set()
                for part in tail:
                    local |= _bound_names(part, descend_functions=True)
                    local |= {a.arg for n in ast.walk(part) if isinstance(n, (*_FUNCTIONS, ast.Lambda)) for a in _all_arguments(n)}
                for part in tail:
                    for node in ast.walk(part):
                        if (
                            isinstance(node, ast.Name)
                            and isinstance(node.ctx, ast.Load)
                            and node.id not in visible
                            and node.id not in local
                            and node.id not in _BUILTINS
                            and not _is_module_dunder(node.id)
                        ):
                            names.add(node.id)
                break
    return len(names)


def _blocks(function: ast.AST):
    """Every statement list inside ``function``'s own body, nested blocks included, nested definitions not."""
    stack = [function.body]
    while stack:
        block = stack.pop()
        yield block
        for statement in block:
            if isinstance(statement, (*_FUNCTIONS, ast.ClassDef)):
                continue
            for field in ("body", "orelse", "finalbody"):
                inner = getattr(statement, field, None)
                if isinstance(inner, list) and inner and isinstance(inner[0], ast.stmt):
                    stack.append(inner)
            for holder in [*getattr(statement, "handlers", ()), *getattr(statement, "cases", ())]:
                stack.append(holder.body)


def _all_arguments(node: ast.AST):
    arguments = node.args
    found = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    found += [a for a in (arguments.vararg, arguments.kwarg) if a is not None]
    return found


def _parameters(function: ast.AST) -> frozenset[str]:
    return frozenset(a.arg for a in _all_arguments(function))


def _bound_names(node: ast.AST, *, descend_functions: bool) -> frozenset[str]:
    """Names a scope binds: stores, loop and ``with`` targets, imports, definitions, handlers, ``global``/``nonlocal``."""
    found: set[str] = set()
    stack = [node]
    while stack:
        current = stack.pop()
        for child in ast.iter_child_nodes(current):
            if isinstance(child, (*_FUNCTIONS, ast.ClassDef)):
                found.add(child.name)
                if descend_functions:
                    stack.append(child)
                continue
            if isinstance(child, ast.Name) and not isinstance(child.ctx, ast.Load):
                found.add(child.id)
            elif isinstance(child, (ast.Import, ast.ImportFrom)):
                for alias in child.names:
                    found.add((alias.asname or alias.name).split(".")[0])
            elif isinstance(child, ast.ExceptHandler) and child.name:
                found.add(child.name)
            elif isinstance(child, (ast.Global, ast.Nonlocal)):
                found.update(child.names)
            elif isinstance(child, ast.MatchAs) and child.name:
                found.add(child.name)
            elif isinstance(child, ast.MatchStar) and child.name:
                found.add(child.name)
            elif isinstance(child, ast.MatchMapping) and child.rest:
                found.add(child.rest)
            elif isinstance(child, _TYPE_PARAMS):
                found.add(child.name)
            elif _TYPE_ALIAS and isinstance(child, _TYPE_ALIAS) and isinstance(child.name, ast.Name):
                found.add(child.name.id)
            stack.append(child)
    return frozenset(found)
