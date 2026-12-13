"""A C# ``[Theory]`` whose rows choose what a substituted service answers for the key.

::

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Creates_User(bool on)
    {
        var factory = new AppFactory();
        factory.SubstituteService((IFeatureService f) => f.IsEnabled(Keys.X).Returns(on));
        ...
    }

The stub is the body of an expression lambda, so no statement of the test holds
it and the test-double pass reads no line to delete. Its value is the theory's
own parameter: each row says which branch that run of the test takes. Once the
read is folded, the rows of the removed value test a branch that is gone, and
the stub configures an answer nothing asks for. So the rows of the removed value
go, and the lambda keeps the substitution, which still answers every other read
with the substitute's default, but stops configuring the key:
``(IFeatureService f) => { }``. A theory with that one parameter is left with
its one row of the kept value, which :mod:`flag_cleanup.cs_kept_tests` makes a
``[Fact]``; a theory with others loses the column and the parameter
(:func:`flag_cleanup.cs_param_pins.theory_spans`). One with no row of the kept
value goes.

Every step is proved, or the file is left as it was for the stub gate, which
refuses the flag:

* ``Returns`` is NSubstitute's: a plain ``using NSubstitute;`` is in scope and
  the repository declares no extension of that name;
* the stub is the whole body of a lambda of one parameter, on that parameter,
  calling an accessor with the key and nothing else, handing ``Returns`` the
  theory's parameter alone;
* the parameter is typed as a type that declares the accessor (or lists one as
  a base): by its own annotation, or, when inferred, by the one type argument
  of the call taking the lambda;
* that call is a statement of its own, the lambda its only argument, and every
  method of its name the repository declares takes one ``Action<T>`` and
  nothing else: an overload taking a ``Func`` could bind the rewritten lambda
  differently, and a method the repository does not declare cannot be judged;
* the theory is ``[Theory]`` and ``bool``-literal ``[InlineData]`` rows and
  nothing else, its parameter read nowhere but at the stub
  (:func:`flag_cleanup.cs_param_pins._theory`);
* with that one parameter, it has two rows or more, exactly one of the kept
  value, and the ``[Fact]`` it then becomes can be written (no file named for
  it, nothing that keeps :func:`flag_cleanup.cs_kept_tests._plan` from it);
* no span the edit cuts holds a comment.

Whether a read of the key survives the run, which a deleted stub of the kept
value would no longer answer, is asked after the rewrite, of the whole checkout
(:mod:`flag_cleanup.cs_surviving_reads`); the flag is refused when one does.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from tree_sitter import Node

from flag_cleanup import cs_param_pins, source_index

#: ``Action<T>`` as a parameter's type, the type argument a simple name.
_ACTION = re.compile(r"(?:global::)?(?:System\s*\.\s*)?Action\s*<\s*[A-Za-z_]\w*\s*>")


@dataclass(frozen=True)
class _Found:
    """One stub this module can resolve."""

    #: The stub, the lambda's whole body.
    body: Node
    theory: cs_param_pins.TheoryRows


def _walk(node: Node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children))


def _text(node: Node, data: bytes) -> str:
    return data[node.start_byte : node.end_byte].decode("utf-8", "replace")


def _simple(spelled: str) -> str:
    return re.split(r"\s*(?:\.|::)\s*", spelled.strip())[-1]


def _method_name(function: Node | None, data: bytes) -> tuple[str, Node | None]:
    """``(name, type argument list)`` of a call's callee: ``M``, ``x.M``,
    ``M<T>`` or ``x.M<T>``."""
    if function is not None and function.type == "member_access_expression":
        function = function.child_by_field_name("name")
    if function is None:
        return "", None
    if function.type == "identifier":
        return _text(function, data), None
    if function.type == "generic_name" and function.named_children and function.named_children[0].type == "identifier":
        arguments = next((c for c in function.named_children if c.type == "type_argument_list"), None)
        return _text(function.named_children[0], data), arguments
    return "", None


def _takes_one_action(repo_dir: str, name: str) -> bool:
    """Whether the repository declares a method named ``name``, and every one
    of them takes one ``Action<T>`` and nothing else."""
    memo = source_index.run_memo("cs_theory_substitutes.takes_one_action")
    key = (source_index.checkout_root(repo_dir), name)
    if memo is not None and key in memo:
        return memo[key]
    from flag_cleanup import wrapper_csharp

    spelled = re.compile(rf"\b{re.escape(name)}\b")
    found = 0
    ok = True
    for source in source_index.files(repo_dir, (".cs",), with_ignored=True):
        try:
            text = Path(source.path).read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            ok = False
            break
        if not spelled.search(text):
            continue
        data = text.encode("utf-8")
        for node in _walk(wrapper_csharp.parse(text)):
            if node.type not in ("method_declaration", "local_function_statement", "delegate_declaration"):
                continue
            named = node.child_by_field_name("name")
            if named is None or _text(named, data) != name:
                continue
            found += 1
            listed = node.child_by_field_name("parameters")
            parameters = [c for c in listed.named_children if c.type == "parameter"] if listed is not None else []
            if (
                node.type != "method_declaration"
                or listed is None
                or len(parameters) != 1
                or any(c.type not in ("parameter",) for c in listed.named_children)
                or any(c.type in ("modifier", "attribute_list") for c in parameters[0].children)
                or parameters[0].child_by_field_name("type") is None
                or not _ACTION.fullmatch(_text(parameters[0].child_by_field_name("type"), data))
            ):
                ok = False
                break
        if not ok:
            break
    result = ok and found > 0
    if memo is not None:
        memo[key] = result
    return result


def _key_spelled(argument: Node, data: bytes, flag_key: str, spellings: frozenset[str]) -> bool:
    """Whether ``argument`` passes the key, positionally and by value: its
    literal, or a spelling of a constant holding it."""
    if argument.type != "argument" or len(argument.children) != 1:
        return False
    spelled = "".join(_text(argument.children[0], data).split())
    return spelled == f'"{flag_key}"' or spelled in spellings


def _find(
    root: Node, data: bytes, flag_key: str, accessors: frozenset[str], types: frozenset[str],
    spellings: frozenset[str], repo_dir: str, skipped: frozenset[tuple[int, int]] = frozenset(),
) -> _Found | None:
    from flag_cleanup import wrapper_csharp

    for stub in _walk(root):
        if stub.type != "invocation_expression" or (stub.start_byte, stub.end_byte) in skipped:
            continue
        setter = stub.child_by_field_name("function")
        if setter is None or setter.type != "member_access_expression":
            continue
        setter_name = setter.child_by_field_name("name")
        if setter_name is None or setter_name.type != "identifier" or _text(setter_name, data) != "Returns":
            continue
        read = setter.child_by_field_name("expression")
        lambda_ = stub.parent
        if read is None or read.type != "invocation_expression" or lambda_ is None or lambda_.type != "lambda_expression":
            continue
        if lambda_.child_by_field_name("body") is None or lambda_.child_by_field_name("body").id != stub.id:
            continue
        # The stub's value: the theory's parameter, alone.
        values = stub.child_by_field_name("arguments")
        items = [c for c in values.named_children if c.type == "argument"] if values is not None else []
        if len(items) != 1 or len(items[0].children) != 1 or items[0].named_children[0].type != "identifier":
            continue
        value = items[0].named_children[0]
        # The read: the accessor with the key, on the lambda's parameter.
        callee = read.child_by_field_name("function")
        if callee is None or callee.type != "member_access_expression":
            continue
        name = callee.child_by_field_name("name")
        receiver = callee.child_by_field_name("expression")
        if name is None or name.type != "identifier" or _text(name, data) not in accessors:
            continue
        arguments = read.child_by_field_name("arguments")
        listed = [c for c in arguments.named_children if c.type == "argument"] if arguments is not None else []
        if len(listed) != 1 or not _key_spelled(listed[0], data, flag_key, spellings):
            continue
        if receiver is None or receiver.type != "identifier":
            continue
        # The lambda's one parameter, and its type.
        declared = lambda_.child_by_field_name("parameters")
        argument = lambda_.parent
        listed_in = argument.parent if argument is not None and argument.type == "argument" else None
        call = listed_in.parent if listed_in is not None and listed_in.type == "argument_list" else None
        if call is None or call.type != "invocation_expression" or len(argument.children) != 1:
            continue
        method, type_arguments = _method_name(call.child_by_field_name("function"), data)
        if declared is None:
            continue
        if declared.type == "implicit_parameter":
            parameter_name = _text(declared, data)
            typed = [c for c in type_arguments.named_children] if type_arguments is not None else []
            type_name = _text(typed[0], data) if len(typed) == 1 and typed[0].type in ("identifier", "qualified_name") else None
        elif declared.type == "parameter_list":
            parameters = [c for c in declared.named_children if c.type == "parameter"]
            if len(parameters) != 1 or len(declared.named_children) != 1:
                continue
            spelled = parameters[0].child_by_field_name("name")
            annotated = parameters[0].child_by_field_name("type")
            if spelled is None or annotated is None or annotated.type not in ("identifier", "qualified_name"):
                continue
            if any(c.type in ("modifier", "attribute_list") for c in parameters[0].children):
                continue
            parameter_name, type_name = _text(spelled, data), _text(annotated, data)
        else:
            continue
        if type_name is None or _simple(type_name) not in types or _text(receiver, data) != parameter_name:
            continue
        if any(c.type == "modifier" for c in lambda_.children):
            continue  # `static`/`async`: another lambda than this module reads
        arguments_of_call = call.child_by_field_name("arguments")
        if arguments_of_call is None or len([c for c in arguments_of_call.named_children if c.type == "argument"]) != 1:
            continue
        if call.parent is None or call.parent.type != "expression_statement":
            continue
        if not wrapper_csharp._nsubstitute_in_scope(stub):
            continue
        theory = cs_param_pins._theory(value, None, data, alone=True)
        if theory is None:
            continue
        if not method or not _takes_one_action(repo_dir, method):
            continue
        return _Found(stub, theory)
    return None


def _holds_comment(root: Node, start: int, end: int) -> bool:
    return any(n.type == "comment" and start < n.end_byte and n.start_byte < end for n in _walk(root))


def _row_lines(theory: cs_param_pins.TheoryRows, data: bytes, kept: str) -> list[tuple[int, int]] | None:
    """The whole line of each row of the other value; ``None`` when one
    shares its line."""
    spans: list[tuple[int, int]] = []
    for attribute_list, _, value in theory.rows:
        if value == kept:
            continue
        start = data.rfind(b"\n", 0, attribute_list.start_byte) + 1
        end = data.find(b"\n", attribute_list.end_byte)
        end = len(data) if end < 0 else end + 1
        if data[start : attribute_list.start_byte].strip() or data[attribute_list.end_byte : end].strip():
            return None
        spans.append((start, end))
    return spans


def _one(
    source: str, root: Node, found: _Found, treatment: bool, repo_dir: str,
    pin: tuple[re.Pattern[str], str] | None = None,
) -> tuple[str, list] | None:
    """``source`` with ``found`` resolved, and what went; ``None`` when it
    cannot be. With ``pin`` (the read's mention and the key, when a read of
    the key outlives the run), the lambda keeps its stub, answering the kept
    literal (:func:`flag_cleanup.mock_stubs._pinned_stub`), instead of
    becoming ``{ }``."""
    from flag_cleanup import cs_kept_tests, mock_stubs, unused, wrapper_csharp

    data = source.encode("utf-8")
    kept = "true" if treatment else "false"
    theory = found.theory
    alone = len(cs_param_pins._parameters(theory.method)) == 1
    kept_rows = sum(1 for _, _, v in theory.rows if v == kept)
    stub = " ".join(_text(found.body, data).split())
    if kept_rows == 0:
        start = mock_stubs._with_leading_comments(theory.method, data)
        result = unused._delete_method(
            source, unused.Candidate(theory.name, start, theory.method.end_byte, mock_stubs.TEST, theory.name)
        )
        return result, [mock_stubs.Removal(mock_stubs.TEST, theory.name)]
    if _holds_comment(root, found.body.start_byte, found.body.end_byte):
        return None
    if alone:
        if len(theory.rows) < 2 or kept_rows != 1:
            return None
        spans = _row_lines(theory, data, kept)
        if spans is None or any(_holds_comment(root, s, e) for s, e in spans):
            return None
        if cs_kept_tests._files_named({theory.name}, repo_dir):
            return None
    else:
        spans = cs_param_pins.theory_spans(theory, data, kept)
        if not spans:
            return None
    body = b"{ }"
    if pin is not None:
        pinned = mock_stubs._pinned_stub(found.body, data, pin[0], treatment, pin[1], repo_dir)
        if pinned is None or mock_stubs.PIN_MARK in source:
            return None
        body = pinned.encode("utf-8")
    edits = sorted([(s, e, b"") for s, e in spans] + [(found.body.start_byte, found.body.end_byte, body)])
    out = data
    for start, end, text in reversed(edits):
        out = out[:start] + text + out[end:]
    result = out.decode("utf-8")
    after = wrapper_csharp.parse(result)
    if mock_stubs._parse_errors(after) > mock_stubs._parse_errors(root):
        return None
    if alone:
        # What `cs_kept_tests` then makes a `[Fact]` of: one it declines would
        # be left with a parameter nothing reads (xUnit1026).
        methods = [m for (_, name), m in cs_kept_tests._methods(after).items() if name == theory.name]
        if len(methods) != 1 or isinstance(cs_kept_tests._plan(methods[0]), str):
            return None
    cut = sum(1 for _, _, v in theory.rows if v != kept)
    parameter = _text(theory.parameter.child_by_field_name("name"), data)
    rows = f"{theory.name}: {cut} of {len(theory.rows)} rows removed" + ("" if alone else f", and parameter `{parameter}`")
    if pin is not None:
        kept_stub = " ".join(mock_stubs.unpin(body.decode("utf-8")).split())
        return result, [mock_stubs.Removal(mock_stubs.PINNED_STUB, kept_stub), mock_stubs.Removal(mock_stubs.TEST_ROWS, rows)]
    return result, [mock_stubs.Removal(mock_stubs.STUB, stub), mock_stubs.Removal(mock_stubs.TEST_ROWS, rows)]


def resolve(
    source: str,
    flag_key: str,
    treatment: bool,
    accessors: Iterable[str],
    spellings: frozenset[str],
    repo_dir: str,
    pin_kept: bool = False,
) -> tuple[str, list]:
    """``source`` with every such stub resolved, and what went (see the
    module docstring). ``source`` itself, and nothing, when none can be.
    ``pin_kept``: a read of the key outlives the run, so each lambda keeps its
    stub answering the kept literal."""
    from flag_cleanup import cs_stub_receivers, mock_stubs, rule_synthesis, wrapper_csharp

    if "Returns" not in source or "InlineData" not in source:
        return source, []
    names = frozenset(rule_synthesis.plain_name(a) for a in accessors)
    if not names or wrapper_csharp._repository_declares_returns(repo_dir):
        return source, []
    types = cs_stub_receivers.declaring_types(source_index.checkout_root(repo_dir), tuple(sorted(names)))
    if not types:
        return source, []
    pin = (
        (
            re.compile(rf"\b(?:{'|'.join(re.escape(n) for n in sorted(names, key=len, reverse=True))})\s*\(\s*"
                       + mock_stubs._key(flag_key, spellings)),
            flag_key,
        )
        if pin_kept
        else None
    )
    removed: list = []
    # Stubs left as they were, by span in the current text: a later one may
    # still be resolved. Forgotten after an edit, which moves every span.
    skipped: set[tuple[int, int]] = set()
    for _ in range(64):
        root = wrapper_csharp.parse(source)
        if root.has_error:
            break
        found = _find(root, source.encode("utf-8"), flag_key, names, types, spellings, repo_dir, frozenset(skipped))
        if found is None:
            break
        done = _one(source, root, found, treatment, repo_dir, pin)
        if done is None:
            skipped.add((found.body.start_byte, found.body.end_byte))
            continue
        source, rows = done
        removed += rows
        skipped.clear()
    return source, removed
