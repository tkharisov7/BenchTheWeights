"""Recognize and correct the list sampler failure observed in R308, without running candidate code."""

import ast
from collections import Counter


class FeaturePreflightError(ValueError):
    def __init__(self, corrected_source):
        super().__init__("The capped sampler indexes a Python list with a NumPy linspace array. "
                         "Select the list elements with scalar integer indices.")
        self.corrected_source = corrected_source


def _scope_nodes(body):
    pending = list(body)
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            pending.extend(ast.iter_child_nodes(node))


def _sampler(fn, selectors):
    """Match only the integer selector from the historical one- or two-return helper."""
    body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    args = [p.arg for p in (*fn.args.posonlyargs, *fn.args.args)]
    if len(args) != 2 or set(args) & {"int", "len", "list", "isinstance"}:
        return None
    seq, cap = args
    match body:
        case [ast.Return(value=ast.IfExp(test=test, body=small, orelse=sampled))]:
            pass
        case [ast.If(test=test, body=[ast.Return(value=small)], orelse=[]), ast.Return(value=sampled)]:
            pass
        case _:
            return None
    if not (isinstance(small, ast.Name) and small.id == seq and ast.unparse(test) == f"len({seq}) <= {cap}"
            and isinstance(sampled, ast.Subscript) and isinstance(sampled.value, ast.Name)
            and sampled.value.id == seq and isinstance(sampled.slice, ast.Call)):
        return None
    index = sampled.slice
    if (ast.unparse(index.func) not in selectors or [ast.unparse(a) for a in index.args] != ["0", f"len({seq}) - 1", cap]
            or len(index.keywords) != 1 or index.keywords[0].arg != "dtype"
            or ast.unparse(index.keywords[0].value) != "int"):
        return None
    return (seq, cap, sampled)


def _arg(call, position, name):
    if position < len(call.args):
        return call.args[position]
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def _list_expr(expr):
    return isinstance(expr, (ast.List, ast.ListComp)) or (
        isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id in ("list", "sorted"))


def _gather_source(source, seq, sampled, names):
    index = "_btw_sample_index"
    while index in names:
        index += "_"
    original = ast.get_source_segment(source, sampled)
    indices = ast.get_source_segment(source, sampled.slice)
    replacement = f"([{seq}[{index}] for {index} in {indices}] if isinstance({seq}, list) else {original})"
    # AST columns are UTF-8 byte offsets. Keep docstrings, comments and unrelated code byte-for-byte.
    encoded = source.encode()
    lines = encoded.splitlines(keepends=True)
    start = sum(map(len, lines[:sampled.lineno-1])) + sampled.col_offset
    end = sum(map(len, lines[:sampled.end_lineno-1])) + sampled.end_col_offset
    return (encoded[:start] + replacement.encode() + encoded[end:]).decode()


def check_feature(source):
    tree = ast.parse(source)
    selectors = {f"{a.asname or 'numpy'}.linspace" for node in tree.body if isinstance(node, ast.Import)
                 for a in node.names if a.name == "numpy"}
    selectors.update(a.asname or "linspace" for node in tree.body if isinstance(node, ast.ImportFrom)
                     and node.module == "numpy" for a in node.names if a.name == "linspace")
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    definitions = Counter(fn.name for fn in functions)
    helpers = {fn.name: info for fn in functions if definitions[fn.name] == 1 and (info := _sampler(fn, selectors))}
    if not helpers:
        return
    protected = {"isinstance", "list", "int", "len", "sorted"}
    for node in _scope_nodes(tree.body):
        if ((isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in protected)
                or (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in protected)
                or (isinstance(node, ast.alias) and (node.asname or node.name) in protected)):
            return

    uses = Counter(n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))
    scopes = [(tree, {})]
    while scopes:
        scope, enclosing = scopes.pop()
        nodes = list(_scope_nodes(scope.body))
        bindings = {}
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            bindings.update((arg.arg, [None]) for arg in ast.walk(scope.args) if isinstance(arg, ast.arg))
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if scope is not tree or node.name not in helpers:
                    bindings.setdefault(node.name, []).append(None)
            elif isinstance(node, ast.alias):
                bindings.setdefault(node.asname or node.name.split(".")[0], []).append(None)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        bindings.setdefault(target.id, []).append(node.value)
        bindings = {**enclosing, **bindings}
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scopes.append((node, bindings))
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            if node.func.id in bindings or node.func.id not in helpers:
                continue
            seq, cap, sampled = helpers[node.func.id]
            value, limit = _arg(node, 0, seq), _arg(node, 1, cap)
            named = isinstance(value, ast.Name)
            values = bindings.get(value.id, []) if named else [value]
            if not values or not all(_list_expr(expr) for expr in values):
                continue
            # A once-read named literal also cannot have grown through an alias or append.
            if (isinstance(limit, ast.Constant) and type(limit.value) is int and (not named or uses[value.id] == 1)
                    and all(isinstance(v, ast.List) and not any(isinstance(e, ast.Starred) for e in v.elts)
                            and len(v.elts) <= limit.value for v in values)):
                continue
            raise FeaturePreflightError(_gather_source(source, seq, sampled, uses))
