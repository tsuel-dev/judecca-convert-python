"""Python -> JIR frontend using Python's built-in `ast` module."""

from __future__ import annotations

import ast
from typing import Dict, List, Optional, Tuple

from ..ir import (
    ArrayDecl,
    ArrayLit,
    Assign,
    AugAssign,
    BinOp,
    BoolLit,
    Break,
    Call,
    ConstDecl,
    Continue,
    ConvertOptions,
    Expr,
    ExprStmt,
    FieldAccess,
    FieldAssign,
    FloatLit,
    ForRange,
    FuncDecl,
    If,
    IfExpr,
    Index,
    IndexAssign,
    IntLit,
    Module,
    Param,
    Print,
    Return,
    Stmt,
    StrLit,
    StructDef,
    StructLit,
    Switch,
    UnaryOp,
    Var,
    VarDecl,
    While,
)

_BINOP_MAP = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "**",
    ast.LShift: "<<",
    ast.RShift: ">>",
    ast.BitOr: "|",
    ast.BitXor: "^",
    ast.BitAnd: "&",
}

_CMPOP_MAP = {
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
}


class PythonParser:
    def __init__(self, source: str, options: ConvertOptions):
        self.source = source
        self.opts = options
        self.mod = Module(source_lang="python", word_width=options.word_width)
        self.declared_locals: set[str] = set()
        self.class_fields: Dict[str, List[str]] = {}
        self.class_methods: Dict[str, Dict[str, str]] = {}
        self.var_classes: Dict[str, str] = {}
        self.current_class: Optional[str] = None

    def parse(self) -> Module:
        tree = ast.parse(self.source)
        # First pass: discover classes and their fields
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                self._prescan_class(node)

        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            elif isinstance(node, ast.ClassDef):
                self._parse_class(node)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.mod.functions.append(self._parse_func(node))
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                val = self._expr(node.value)
                if name.isupper() and isinstance(val, (IntLit, UnaryOp, BinOp)):
                    self.mod.consts.append(ConstDecl(name, val))
                else:
                    self.mod.top_stmts.extend(self._stmt(node))
            elif isinstance(node, ast.If) and self._is_main_guard(node):
                for s in node.body:
                    self.mod.top_stmts.extend(self._stmt(s))
            else:
                self.mod.top_stmts.extend(self._stmt(node))

        return self.mod

    def _is_main_guard(self, node: ast.If) -> bool:
        t = node.test
        if isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq):
            if isinstance(t.left, ast.Name) and t.left.id == "__name__":
                if len(t.comparators) == 1 and isinstance(t.comparators[0], ast.Constant):
                    return t.comparators[0].value == "__main__"
        return False

    def _prescan_class(self, cls: ast.ClassDef) -> None:
        fields: List[str] = []
        methods: Dict[str, str] = {}
        for item in cls.body:
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                if item.target.id not in fields:
                    fields.append(item.target.id)
            elif isinstance(item, ast.FunctionDef):
                methods[item.name] = f"{cls.name}_{item.name}"
                if item.name == "__init__":
                    for stmt in ast.walk(item):
                        if isinstance(stmt, ast.Assign):
                            for tgt in stmt.targets:
                                if (
                                    isinstance(tgt, ast.Attribute)
                                    and isinstance(tgt.value, ast.Name)
                                    and tgt.value.id == "self"
                                    and tgt.attr not in fields
                                ):
                                    fields.append(tgt.attr)
        self.class_fields[cls.name] = fields
        self.class_methods[cls.name] = methods
        if fields:
            self.mod.structs.append(StructDef(cls.name, [(f, "word") for f in fields]))

    def _parse_class(self, cls: ast.ClassDef) -> None:
        self.current_class = cls.name
        for item in cls.body:
            if isinstance(item, ast.FunctionDef):
                if item.name == "__init__":
                    continue
                fn = self._parse_func(item, class_name=cls.name)
                self.mod.functions.append(fn)
        self.current_class = None

    def _parse_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef, class_name: Optional[str] = None) -> FuncDecl:
        prev_locals = self.declared_locals
        prev_vcls = self.var_classes
        self.declared_locals = set()
        self.var_classes = {}

        params: List[Param] = []
        for idx, arg in enumerate(node.args.args):
            if class_name and idx == 0 and arg.arg == "self":
                params.append(Param("self", class_name))
                self.var_classes["self"] = class_name
                self.declared_locals.add("self")
                continue
            p_ty = "word"
            if isinstance(arg.annotation, ast.Name) and arg.annotation.id in self.class_fields:
                p_ty = arg.annotation.id
                self.var_classes[arg.arg] = p_ty
            params.append(Param(arg.arg, p_ty))
            self.declared_locals.add(arg.arg)

        body: List[Stmt] = []
        for s in node.body:
            # Skip docstrings
            if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
                continue
            body.extend(self._stmt(s))

        self.declared_locals = prev_locals
        self.var_classes = prev_vcls
        fname = f"{class_name}_{node.name}" if class_name else node.name
        return FuncDecl(name=fname, params=params, return_type="word", body=body)

    def _stmt(self, node: ast.stmt) -> List[Stmt]:
        if isinstance(node, ast.Pass):
            return []

        if isinstance(node, ast.Break):
            return [Break()]

        if isinstance(node, ast.Continue):
            return [Continue()]

        if isinstance(node, ast.Return):
            return [Return(self._expr(node.value) if node.value is not None else IntLit(0))]

        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            val = self._expr(node.value) if node.value is not None else IntLit(0)
            return self._assign_var(node.target.id, val)

        if isinstance(node, ast.Assign):
            # Tuple unpack: a, b = b, a + b
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple) and isinstance(node.value, ast.Tuple):
                tgts = node.targets[0].elts
                vals = node.value.elts
                if len(tgts) == len(vals):
                    stmts: List[Stmt] = []
                    tmps: List[str] = []
                    for i, v in enumerate(vals):
                        tn = f"_py_tmp_{node.lineno}_{i}"
                        tmps.append(tn)
                        stmts.append(VarDecl(tn, self._expr(v), mutable=False))
                    for t, tn in zip(tgts, tmps):
                        if isinstance(t, ast.Name):
                            stmts.extend(self._assign_var(t.id, Var(tn)))
                    return stmts

            val = self._expr(node.value)
            out: List[Stmt] = []
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    out.extend(self._assign_var(tgt.id, val))
                elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                    out.append(IndexAssign(tgt.value.id, self._expr(tgt.slice), val))
                elif isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name):
                    out.append(FieldAssign(tgt.value.id, tgt.attr, val))
            return out

        if isinstance(node, ast.AugAssign):
            op = _BINOP_MAP.get(type(node.op), "+")
            val = self._expr(node.value)
            if isinstance(node.target, ast.Name):
                if op == "**":
                    return [Assign(node.target.id, BinOp("**", Var(node.target.id), val))]
                return [AugAssign(node.target.id, op, val)]
            if isinstance(node.target, ast.Attribute) and isinstance(node.target.value, ast.Name):
                t = node.target
                return [FieldAssign(t.value.id, t.attr, BinOp(op, FieldAccess(Var(t.value.id), t.attr), val))]
            if isinstance(node.target, ast.Subscript) and isinstance(node.target.value, ast.Name):
                t = node.target
                idx = self._expr(t.slice)
                return [IndexAssign(t.value.id, idx, BinOp(op, Index(Var(t.value.id), idx), val))]
            return []

        if isinstance(node, ast.If):
            cond = self._expr(node.test)
            then_b = self._stmts(node.body)
            elifs: List[Tuple[Expr, List[Stmt]]] = []
            else_b: List[Stmt] = []
            cur_else = node.orelse
            while len(cur_else) == 1 and isinstance(cur_else[0], ast.If):
                ei = cur_else[0]
                elifs.append((self._expr(ei.test), self._stmts(ei.body)))
                cur_else = ei.orelse
            if cur_else:
                else_b = self._stmts(cur_else)
            return [If(cond=cond, then_body=then_b, elifs=elifs, else_body=else_b)]

        if isinstance(node, ast.While):
            return [While(cond=self._expr(node.test), body=self._stmts(node.body))]

        if isinstance(node, ast.For):
            if isinstance(node.target, ast.Name):
                vname = node.target.id
                self.declared_locals.add(vname)
                if isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range":
                    args = node.iter.args
                    start: Expr = IntLit(0)
                    end: Expr = IntLit(0)
                    step: Optional[Expr] = None
                    if len(args) == 1:
                        end = self._expr(args[0])
                    elif len(args) == 2:
                        start = self._expr(args[0])
                        end = self._expr(args[1])
                    elif len(args) >= 3:
                        start = self._expr(args[0])
                        end = self._expr(args[1])
                        step = self._expr(args[2])
                    return [ForRange(var=vname, start=start, end=end, inclusive=False, step=step, body=self._stmts(node.body))]
                # Iterating over a known list variable: for x in arr:
                if isinstance(node.iter, ast.Name):
                    arr_name = node.iter.id
                    idx_var = f"_iter_{vname}_{node.lineno}"
                    body = [VarDecl(vname, Index(Var(arr_name), Var(idx_var)), mutable=True)] + self._stmts(node.body)
                    return [ForRange(var=idx_var, start=IntLit(0), end=Call("_builtin_len", [Var(arr_name)]), body=body)]
            self.mod.warn("Complex Python `for` iterator skipped or approximated.", line=node.lineno)
            return []

        # Python 3.10+ match/case
        if hasattr(ast, "Match") and isinstance(node, ast.Match):
            subj = self._expr(node.subject)
            cases: List[Tuple[List[Expr], List[Stmt]]] = []
            default_b: List[Stmt] = []
            for mc in node.cases:
                pat = mc.pattern
                if isinstance(pat, ast.MatchAs) and pat.pattern is None and pat.name is None:
                    default_b = self._stmts(mc.body)
                elif isinstance(pat, ast.MatchValue):
                    cases.append(([self._expr(pat.value)], self._stmts(mc.body)))
                elif isinstance(pat, ast.MatchOr):
                    vals = [self._expr(p.value) for p in pat.patterns if isinstance(p, ast.MatchValue)]
                    cases.append((vals, self._stmts(mc.body)))
            return [Switch(expr=subj, cases=cases, default_body=default_b)]

        if isinstance(node, ast.Expr):
            # print(...) -> Print(...)
            if (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "print"
            ):
                if not node.value.args:
                    return [Print(IntLit(0))]
                return [Print(self._expr(a)) for a in node.value.args]
            return [ExprStmt(self._expr(node.value))]

        if isinstance(node, ast.Assert):
            return []

        self.mod.warn(f"Unsupported Python statement `{type(node).__name__}` skipped.", line=getattr(node, "lineno", 0))
        return []

    def _assign_var(self, name: str, val: Expr) -> List[Stmt]:
        if isinstance(val, StructLit):
            self.var_classes[name] = val.struct_name
        if isinstance(val, ArrayLit):
            self.declared_locals.add(name)
            return [ArrayDecl(name, val.elements, len(val.elements))]
        if name in self.declared_locals:
            return [Assign(name, val)]
        self.declared_locals.add(name)
        return [VarDecl(name, val, mutable=True)]

    def _stmts(self, body: List[ast.stmt]) -> List[Stmt]:
        out: List[Stmt] = []
        for s in body:
            out.extend(self._stmt(s))
        return out

    def _expr(self, node: ast.expr) -> Expr:
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool):
                return BoolLit(v)
            if isinstance(v, int):
                return IntLit(v)
            if isinstance(v, float):
                return FloatLit(v)
            if isinstance(v, str):
                return StrLit(v)
            return IntLit(0)

        if isinstance(node, ast.Name):
            return Var(node.id)

        if isinstance(node, ast.List):
            return ArrayLit([self._expr(e) for e in node.elts])

        if isinstance(node, ast.Tuple):
            return ArrayLit([self._expr(e) for e in node.elts])

        if isinstance(node, ast.Subscript):
            return Index(self._expr(node.value), self._expr(node.slice))

        if isinstance(node, ast.Attribute):
            return FieldAccess(self._expr(node.value), node.attr)

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return UnaryOp("!", self._expr(node.operand))
            if isinstance(node.op, ast.USub):
                return UnaryOp("-", self._expr(node.operand))
            if isinstance(node.op, ast.UAdd):
                return UnaryOp("+", self._expr(node.operand))
            if isinstance(node.op, ast.Invert):
                return UnaryOp("~", self._expr(node.operand))

        if isinstance(node, ast.BinOp):
            op = _BINOP_MAP.get(type(node.op), "+")
            return BinOp(op, self._expr(node.left), self._expr(node.right))

        if isinstance(node, ast.BoolOp):
            op = "&&" if isinstance(node.op, ast.And) else "||"
            acc = self._expr(node.values[0])
            for nxt in node.values[1:]:
                acc = BinOp(op, acc, self._expr(nxt))
            return acc

        if isinstance(node, ast.Compare):
            # Support Python chained comparisons like `0 <= x < 10`
            left = self._expr(node.left)
            parts: List[Expr] = []
            for op_node, comp in zip(node.ops, node.comparators):
                right = self._expr(comp)
                op_s = _CMPOP_MAP.get(type(op_node), "==")
                parts.append(BinOp(op_s, left, right))
                left = right
            acc = parts[0]
            for p in parts[1:]:
                acc = BinOp("&&", acc, p)
            return acc

        if isinstance(node, ast.IfExp):
            return IfExpr(self._expr(node.test), self._expr(node.body), self._expr(node.orelse))

        if isinstance(node, ast.Call):
            args = [self._expr(a) for a in node.args]
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
                # Class instantiation -> StructLit
                if fn_name in self.class_fields:
                    fnames = self.class_fields[fn_name]
                    pairs = [(fnames[i], args[i]) for i in range(min(len(fnames), len(args)))]
                    return StructLit(fn_name, pairs)
                builtin_map = {
                    "abs": "_builtin_abs",
                    "min": "_builtin_min",
                    "max": "_builtin_max",
                    "pow": "_builtin_pow",
                    "len": "_builtin_len",
                    "int": "_builtin_int",
                    "bool": "_builtin_int",
                    "float": "_builtin_int",
                }
                return Call(builtin_map.get(fn_name, fn_name), args)
            if isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if isinstance(node.func.value, ast.Name):
                    obj = node.func.value.id
                    if obj == "math":
                        if attr in ("sqrt", "isqrt"):
                            return Call("_builtin_sqrt", args)
                        if attr == "fabs":
                            return Call("_builtin_abs", args)
                        if attr == "pow":
                            return Call("_builtin_pow", args)
                        if attr in ("floor", "ceil", "trunc"):
                            return Call("_builtin_int", args)
                    # Method call on class instance
                    cls = self.var_classes.get(obj)
                    if cls and attr in self.class_methods.get(cls, {}):
                        return Call(self.class_methods[cls][attr], [Var(obj)] + args)
                return Call(attr, args)

        return IntLit(0)


def parse_python(source: str, options: ConvertOptions) -> Module:
    """Parse Python source into JIR."""
    return PythonParser(source, options).parse()
