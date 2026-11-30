"""Table 5: lines of source code (excluding blank lines and comments/docstrings) of the
relational operator implementations in this TQP reproduction."""
import ast
import io
import json
import os
import tokenize

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "tqp")


def sloc(src: str) -> int:
    """count non-blank, non-comment, non-docstring lines"""
    doc_lines = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Module, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant) \
                    and isinstance(node.body[0].value.value, str):
                doc_lines.update(range(node.body[0].lineno, node.body[0].end_lineno + 1))
    code_lines = set()
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                        tokenize.ENDMARKER):
            continue
        for l in range(tok.start[0], tok.end[0] + 1):
            code_lines.add(l)
    return len(code_lines - doc_lines)


def func_src(path, names):
    src = open(path).read()
    tree = ast.parse(src)
    lines = src.splitlines()
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            out.append("\n".join(lines[node.lineno - 1:node.end_lineno]))
    import textwrap
    return "\n".join(textwrap.dedent(s) for s in out)


def main():
    j = os.path.join(PKG, "kernels", "join.py")
    r = os.path.join(PKG, "operators", "relational.py")
    s = os.path.join(PKG, "kernels", "sort.py")
    res = {
        "hash_join": sloc(func_src(j, ["hash_join", "hash_table_size", "next_pow2", "normalize_keys"]) + "\n" +
                          func_src(r, ["JoinOp", "_cat_cols"])),
        "sort_join": sloc(func_src(j, ["sort_join", "exists_mask", "normalize_keys", "nested_loop_pairs"]) + "\n" +
                          func_src(r, ["JoinOp", "_cat_cols"])),
        "aggregation_sort_based": sloc(func_src(r, ["AggregateOp", "_fill_value"]) + "\n" +
                                       func_src(s, ["composite_key", "lexsort", "key_tensors", "float_to_ordered_int"])),
    }
    total = 0
    for root, _, files in os.walk(PKG):
        for f in files:
            if f.endswith(".py"):
                total += sloc(open(os.path.join(root, f)).read())
    res["tqp_total"] = total
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(HERE, "..", "results", "table5_loc.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
