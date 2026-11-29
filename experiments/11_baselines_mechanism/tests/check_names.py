"""A small stand-in for pyflakes (not installed here): lists names that a cell reads but never defines anywhere
(module level, function arguments, local assignments, imports, comprehension variables), and module-level names
that are never read. Usage: python -I tests/check_names.py cell2_experiment.py [extra names defined by cell 1 ...]"""
import ast, builtins, sys

path, given = sys.argv[1], set(sys.argv[2:])
tree = ast.parse(open(path, encoding="utf-8").read())
defined, loaded = set(dir(builtins)) | given, {}
for node in ast.walk(tree):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        defined.add(node.name)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        a = node.args
        for arg in a.args + a.kwonlyargs + a.posonlyargs + ([a.vararg] if a.vararg else []) + ([a.kwarg] if a.kwarg else []):
            defined.add(arg.arg)
    if isinstance(node, ast.Name):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            defined.add(node.id)
        else:
            loaded.setdefault(node.id, node.lineno)
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        for alias in node.names:
            defined.add((alias.asname or alias.name).split(".")[0])
    if isinstance(node, ast.ExceptHandler) and node.name:
        defined.add(node.name)
    if isinstance(node, ast.Global):
        pass
missing = {n: l for n, l in loaded.items() if n not in defined}
print("read but never defined:", missing or "none")
top = {t.id for node in tree.body if isinstance(node, ast.Assign) for t in node.targets if isinstance(t, ast.Name)}
top |= {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
print("defined at module level but never read:", sorted(n for n in top if n not in loaded) or "none")
