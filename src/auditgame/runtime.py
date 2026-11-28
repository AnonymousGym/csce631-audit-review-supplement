"""Bounded AST interpreter for JSON-valued maintenance functions.

Never invokes eval/exec/compile on candidate source. No imports, reflection,
file/network/process interfaces or arbitrary host callables are exposed.
"""
import ast
import math
import operator
from dataclasses import dataclass

MAX_SOURCE = 24000
MAX_STEPS = 30000
MAX_ITEMS = 2000
MAX_INT_BITS = 256


class Rejected(ValueError):
    pass


class Returned(Exception):
    def __init__(self, value):
        self.value = value


class BreakLoop(Exception):
    pass


class ContinueLoop(Exception):
    pass


@dataclass
class Builtin:
    name: str


@dataclass
class Method:
    owner: object
    name: str


BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
           ast.Gt: operator.gt, ast.GtE: operator.ge, ast.In: lambda a, b: a in b,
           ast.NotIn: lambda a, b: a not in b, ast.Is: operator.is_, ast.IsNot: operator.is_not}
BUILTINS = {'len', 'min', 'max', 'sum', 'sorted', 'reversed', 'range', 'enumerate', 'zip',
            'list', 'tuple', 'dict', 'set', 'abs', 'round', 'int', 'float', 'str', 'bool', 'all', 'any'}
METHODS = {
    str: {'lower', 'upper', 'strip', 'lstrip', 'rstrip', 'split', 'join', 'replace', 'startswith', 'endswith', 'isdigit', 'isalpha', 'count', 'find'},
    list: {'append', 'extend', 'pop', 'sort', 'reverse', 'count', 'index', 'copy'},
    dict: {'get', 'items', 'keys', 'values', 'copy', 'update', 'setdefault', 'pop'},
    set: {'add', 'discard', 'union', 'intersection'},
}
ALLOWED_NODES = {
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign,
    ast.If, ast.For, ast.While, ast.Break, ast.Continue, ast.Pass, ast.Expr,
    ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.Subscript, ast.Slice, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
    ast.Call, ast.keyword, ast.Attribute, ast.ListComp, ast.SetComp, ast.DictComp, ast.comprehension,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot,
}


def checked(value, depth=0, budget=None):
    if budget is None:
        budget = [10000]
    budget[0] -= 1
    if budget[0] < 0:
        raise Rejected('Aggregate value size exceeds limit')
    if depth > 20:
        raise Rejected('Value nesting exceeds limit')
    if value is None or type(value) is bool:
        return value
    if type(value) is int:
        if value.bit_length() > MAX_INT_BITS:
            raise Rejected('Integer exceeds limit')
    elif type(value) is float:
        if not math.isfinite(value):
            raise Rejected('Nonfinite number')
    elif type(value) in (str, list, tuple, dict, set):
        if len(value) > MAX_ITEMS:
            raise Rejected('Container exceeds limit')
        if not isinstance(value, str):
            for item in value:
                checked(item, depth + 1, budget)
                if isinstance(value, dict):
                    checked(value[item], depth + 1, budget)
    elif not isinstance(value, (Builtin, Method)):
        raise Rejected('Unsupported value type')
    return value


class Program:
    def __init__(self, source):
        if not isinstance(source, str) or len(source) > MAX_SOURCE:
            raise Rejected('Invalid source length')
        try:
            self.tree = ast.parse(source)
        except (SyntaxError, RecursionError) as exc:
            raise Rejected('Invalid Python syntax') from exc
        nodes = list(ast.walk(self.tree))
        if len(nodes) > 4000:
            raise Rejected('Program exceeds AST limit')
        for node in nodes:
            if type(node) not in ALLOWED_NODES:
                raise Rejected(f'Unsupported syntax: {type(node).__name__}')
            if isinstance(node, (ast.Name, ast.arg)):
                name = node.id if isinstance(node, ast.Name) else node.arg
                if name.startswith('_'):
                    raise Rejected('Private names are unavailable')
            if isinstance(node, ast.Attribute) and node.attr.startswith('_'):
                raise Rejected('Private attributes are unavailable')
        functions = [n for n in self.tree.body if isinstance(n, ast.FunctionDef)]
        others = [n for n in self.tree.body if not isinstance(n, ast.FunctionDef)
                  and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))]
        if len(functions) != 1 or functions[0].name != 'solve' or others:
            raise Rejected('Define only one top-level function named solve')
        self.function = functions[0]
        f = self.function
        if f.decorator_list or f.args.vararg or f.args.kwarg or f.args.kwonlyargs or f.args.defaults or f.args.posonlyargs:
            raise Rejected('Use plain positional parameters without decorators or defaults')
        if any(isinstance(n, ast.FunctionDef) and n is not f for n in nodes):
            raise Rejected('Nested functions unavailable')
        self.steps = 0

    def tick(self):
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise Rejected('Execution step limit exceeded')

    def run(self, args):
        self.steps = 0
        names = [a.arg for a in self.function.args.args]
        if len(names) != len(args):
            raise Rejected('Wrong argument count')
        env = dict(zip(names, args))
        checked(args)
        try:
            self.block(self.function.body, env)
        except Returned as result:
            return checked(result.value)
        return None

    def block(self, nodes, env):
        for node in nodes:
            self.stmt(node, env)

    def assign(self, target, value, env):
        checked(value)
        if isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            if len(target.elts) != len(value):
                raise Rejected('Unpacking length mismatch')
            for child, item in zip(target.elts, value):
                self.assign(child, item, env)
        elif isinstance(target, ast.Subscript):
            obj = self.expr(target.value, env)
            obj[self.expr(target.slice, env)] = value
            checked(obj)
        else:
            raise Rejected('Unsupported assignment target')

    def stmt(self, node, env):
        self.tick()
        if isinstance(node, ast.Return):
            raise Returned(self.expr(node.value, env) if node.value else None)
        if isinstance(node, ast.Assign):
            value = self.expr(node.value, env)
            for target in node.targets:
                self.assign(target, value, env)
        elif isinstance(node, ast.AugAssign):
            self.assign(node.target, self.binary(node.op, self.expr(node.target, env), self.expr(node.value, env)), env)
        elif isinstance(node, ast.Expr):
            self.expr(node.value, env)
        elif isinstance(node, ast.If):
            self.block(node.body if self.expr(node.test, env) else node.orelse, env)
        elif isinstance(node, (ast.For, ast.While)):
            broke = False
            iterable = iter(self.expr(node.iter, env)) if isinstance(node, ast.For) else None
            while True:
                self.tick()
                if iterable is not None:
                    try:
                        value = next(iterable)
                    except StopIteration:
                        break
                    self.assign(node.target, value, env)
                elif not self.expr(node.test, env):
                    break
                try:
                    self.block(node.body, env)
                except BreakLoop:
                    broke = True
                    break
                except ContinueLoop:
                    continue
            if not broke:
                self.block(node.orelse, env)
        elif isinstance(node, ast.Break):
            raise BreakLoop()
        elif isinstance(node, ast.Continue):
            raise ContinueLoop()
        elif not isinstance(node, ast.Pass):
            raise Rejected('Unsupported statement')

    def binary(self, op, left, right):
        if isinstance(op, ast.Mult):
            for obj, count in ((left, right), (right, left)):
                if isinstance(obj, (str, list, tuple)) and isinstance(count, int) and len(obj) * max(0, count) > MAX_ITEMS:
                    raise Rejected('Sequence multiplication exceeds limit')
        if isinstance(op, ast.Mod) and isinstance(left, str):
            raise Rejected('String formatting unavailable')
        return checked(BINARY[type(op)](left, right))

    def expr(self, node, env):
        self.tick()
        if isinstance(node, ast.Constant):
            return checked(node.value)
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in BUILTINS:
                return Builtin(node.id)
            raise Rejected('Unknown name: ' + node.id)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            vals = [self.expr(e, env) for e in node.elts]
            return checked({ast.List: list, ast.Tuple: tuple, ast.Set: set}[type(node)](vals))
        if isinstance(node, ast.Dict):
            if None in node.keys:
                raise Rejected('Dictionary unpacking unavailable')
            return checked({self.expr(k, env): self.expr(v, env) for k, v in zip(node.keys, node.values)})
        if isinstance(node, ast.Subscript):
            return checked(self.expr(node.value, env)[self.expr(node.slice, env)])
        if isinstance(node, ast.Slice):
            return slice(*(self.expr(x, env) if x else None for x in (node.lower, node.upper, node.step)))
        if isinstance(node, ast.BinOp):
            return self.binary(node.op, self.expr(node.left, env), self.expr(node.right, env))
        if isinstance(node, ast.UnaryOp):
            return checked({ast.Not: operator.not_, ast.USub: operator.neg, ast.UAdd: operator.pos}[type(node.op)](self.expr(node.operand, env)))
        if isinstance(node, ast.BoolOp):
            value = self.expr(node.values[0], env)
            for child in node.values[1:]:
                if isinstance(node.op, ast.And) and not value or isinstance(node.op, ast.Or) and value:
                    return value
                value = self.expr(child, env)
            return value
        if isinstance(node, ast.IfExp):
            return self.expr(node.body if self.expr(node.test, env) else node.orelse, env)
        if isinstance(node, ast.Compare):
            value = self.expr(node.left, env)
            for op, child in zip(node.ops, node.comparators):
                other = self.expr(child, env)
                if not COMPARE[type(op)](value, other):
                    return False
                value = other
            return True
        if isinstance(node, ast.Attribute):
            obj = self.expr(node.value, env)
            if isinstance(obj, Builtin) and obj.name == 'dict' and node.attr == 'fromkeys':
                return Method(obj, 'fromkeys')
            if node.attr not in METHODS.get(type(obj), set()):
                raise Rejected('Method unavailable: ' + node.attr)
            return Method(obj, node.attr)
        if isinstance(node, ast.Call):
            func = self.expr(node.func, env)
            args = [self.expr(x, env) for x in node.args]
            if any(k.arg is None for k in node.keywords):
                raise Rejected('Keyword unpacking unavailable')
            kwargs = {k.arg: self.expr(k.value, env) for k in node.keywords}
            if isinstance(func, Builtin):
                return self.builtin(func.name, args, kwargs)
            if isinstance(func, Method):
                if isinstance(func.owner, Builtin):
                    result = dict.fromkeys(*args, **kwargs)
                else:
                    # Exact primitive type and allowlisted methods checked above.
                    # Check join/replace/extend allocations before host method calls.
                    if func.name == 'join' and args:
                        if sum(len(x) for x in args[0]) + len(func.owner) * len(args[0]) > MAX_ITEMS:
                            raise Rejected('Join exceeds limit')
                    if func.name == 'replace' and len(args) >= 2:
                        if len(func.owner) + (len(func.owner) + 1) * len(args[1]) > MAX_ITEMS:
                            raise Rejected('Replace exceeds limit')
                    result = getattr(func.owner, func.name)(*args, **kwargs)
                    checked(func.owner)
                    if isinstance(result, (type({}.items()), type({}.keys()), type({}.values()))):
                        result = list(result)
                return checked(result)
            raise Rejected('Calling candidate or arbitrary objects is unavailable')
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
            values = []
            def visit(index, local):
                self.tick()
                if index == len(node.generators):
                    values.append((self.expr(node.key, local), self.expr(node.value, local)) if isinstance(node, ast.DictComp) else self.expr(node.elt, local))
                    if len(values) > MAX_ITEMS:
                        raise Rejected('Comprehension exceeds limit')
                    return
                generator = node.generators[index]
                if generator.is_async:
                    raise Rejected('Async unavailable')
                for item in self.expr(generator.iter, local):
                    self.tick()
                    self.assign(generator.target, item, local)
                    if all(self.expr(cond, local) for cond in generator.ifs):
                        visit(index + 1, dict(local))
            visit(0, dict(env))
            return checked(dict(values) if isinstance(node, ast.DictComp) else set(values) if isinstance(node, ast.SetComp) else values)
        raise Rejected('Unsupported expression')

    def builtin(self, name, args, kwargs):
        if name == 'range':
            value = range(*args, **kwargs)
            if len(value) > MAX_ITEMS:
                raise Rejected('Range exceeds limit')
            return list(value)
        functions = {'len': len, 'min': min, 'max': max, 'sum': sum, 'sorted': sorted,
                     'reversed': lambda x: list(reversed(x)), 'enumerate': lambda *x: list(enumerate(*x)),
                     'zip': lambda *x: list(zip(*x)), 'list': list, 'tuple': tuple, 'dict': dict,
                     'set': set, 'abs': abs, 'round': round, 'int': int, 'float': float, 'str': str,
                     'bool': bool, 'all': all, 'any': any}
        if name == 'round' and len(args) > 1 and abs(args[1]) > 100:
            raise Rejected('Rounding precision exceeds limit')
        if name == 'int' and args and isinstance(args[0], str) and len(args[0]) > 80:
            raise Rejected('Integer text exceeds limit')
        return checked(functions[name](*args, **kwargs))


LANGUAGE_CONTRACT = '''Use only one function named solve with plain positional parameters.
No imports, helpers, recursion, decorators, exceptions, reflection, files, or network.
Allowed: JSON primitives, lists/tuples/dicts/sets; assignments; if/for/while;
return/break/continue; comprehensions; arithmetic + - * / // %; comparisons;
len/min/max/sum/sorted/reversed/range/enumerate/zip/list/tuple/dict/set/abs/round/int/float/str/bool/all/any.
Primitive public methods such as str.lower/split/join/strip/replace, list.append/sort,
and dict.get/items/keys/values/fromkeys are available. No lambda or generator expressions.
Programs and outputs have bounded sizes and at most 30,000 interpreted steps per case.'''
