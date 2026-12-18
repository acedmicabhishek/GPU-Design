#!/usr/bin/env python3
"""emberc.py - a tiny compiler from Ember-C to Ember assembly.

Ember-C is a minimal C-like kernel language:

    kernel void name(float* a, int* b, int n, float s) { ... }

    types        int, float; pointer parameters int* / float* (global memory)
    shared       shared float tile[64];      (static, per workgroup)
    statements   int x = e;  x = e;  x += e;  a[i] = e;  if (c) S else S
                 while (c) S   for (init; c; step) S   { ... }   barrier();
    operators    + - * << >> & | ^ ~ ! < <= > >= == != && ||  (casts (int) (float))
                 (no / or %: Ember v1 has no divide; && and || evaluate both sides)
    built-ins    tid() ntid() wgid() nwg() lane()  atomic_add(int_ptr, index, value)

Usage:
    python3 emberc.py kernel.ec            # assembly to stdout
    python3 emberc.py kernel.ec -o k.s

Pipeline: source -> tokens (lexer) -> AST (parser) -> assembly (code generator)
-> machine code (ember_as.py). Standard library only.
"""

import re
import struct
import sys

STACK_DEPTH = 16


class CompileError(Exception):
    def __init__(self, line, msg):
        super().__init__(f'line {line}: {msg}')
        self.line, self.msg = line, msg


# =============================================================================
# 1. Lexer: source text -> list of (kind, value, line)
# =============================================================================
TOKEN_RE = re.compile(r'''
    (?P<ws>[ \t\r\n]+)
  | (?P<comment>//[^\n]*|/\*.*?\*/)
  | (?P<float>(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?f?|\d+[eE][-+]?\d+f?)
  | (?P<int>0[xX][0-9a-fA-F]+|\d+)
  | (?P<id>[A-Za-z_]\w*)
  | (?P<op><<=|>>=|<<|>>|<=|>=|==|!=|&&|\|\||[-+*&|^]=|[-+*/%<>=!~&|^(){}\[\];,])
''', re.X | re.S)
KEYWORDS = {'kernel', 'void', 'int', 'float', 'shared', 'if', 'else', 'while', 'for'}


def tokenize(src):
    tokens, pos, line = [], 0, 1
    while pos < len(src):
        m = TOKEN_RE.match(src, pos)
        if not m:
            raise CompileError(line, f'unexpected character {src[pos]!r}')
        kind, text = m.lastgroup, m.group()
        if kind == 'id' and text in KEYWORDS:
            kind = 'kw'
        if kind not in ('ws', 'comment'):
            tokens.append((kind, text, line))
        line += text.count('\n')
        pos = m.end()
    tokens.append(('eof', '', line))
    return tokens


# =============================================================================
# 2. Parser: tokens -> AST (recursive descent, precedence climbing)
# =============================================================================
class Node:
    def __init__(self, kind, line, **fields):
        self.kind, self.line = kind, line
        self.__dict__.update(fields)

    def __repr__(self):
        f = ', '.join(f'{k}={v!r}' for k, v in self.__dict__.items() if k not in ('kind', 'line'))
        return f'{self.kind}({f})'


PREC = {'||': 1, '&&': 2, '|': 3, '^': 4, '&': 5, '==': 6, '!=': 6,
        '<': 7, '<=': 7, '>': 7, '>=': 7, '<<': 8, '>>': 8, '+': 9, '-': 9,
        '*': 10, '/': 10, '%': 10}


class Parser:
    def __init__(self, tokens):
        self.toks, self.i = tokens, 0

    def peek(self, k=0):
        return self.toks[self.i + k]

    def next(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def accept(self, value):
        if self.peek()[1] == value and self.peek()[0] in ('op', 'kw'):
            return self.next()
        return None

    def expect(self, value):
        t = self.next()
        if t[1] != value:
            raise CompileError(t[2], f"expected '{value}', found '{t[1] or 'end of file'}'")
        return t

    def ident(self):
        t = self.next()
        if t[0] != 'id':
            raise CompileError(t[2], f"expected a name, found '{t[1]}'")
        return t[1]

    def base_type(self):
        t = self.next()
        if t[1] not in ('int', 'float'):
            raise CompileError(t[2], f"expected 'int' or 'float', found '{t[1]}'")
        return t[1]

    # kernel void name ( params ) block
    def kernel(self):
        line = self.expect('kernel')[2]
        self.expect('void')
        name = self.ident()
        self.expect('(')
        params = []
        if not self.accept(')'):
            while True:
                ty = self.base_type()
                ptr = bool(self.accept('*'))
                params.append((self.ident(), ty, ptr))
                if self.accept(')'):
                    break
                self.expect(',')
        body = self.block()
        if self.peek()[0] != 'eof':
            raise CompileError(self.peek()[2], 'text after the kernel body')
        return Node('kernel', line, name=name, params=params, body=body)

    def block(self):
        line = self.expect('{')[2]
        stmts = []
        while not self.accept('}'):
            if self.peek()[0] == 'eof':
                raise CompileError(line, f"'{{' is never closed")
            stmts.append(self.statement())
        return Node('block', line, stmts=stmts)

    def statement(self):
        kind, val, line = self.peek()
        if val == '{' and kind == 'op':
            return self.block()
        if kind == 'kw' and val == 'if':
            self.next()
            self.expect('(')
            cond = self.expr()
            self.expect(')')
            then = self.statement()
            els = self.statement() if self.accept('else') else None
            return Node('if', line, cond=cond, then=then, els=els)
        if kind == 'kw' and val == 'while':
            self.next()
            self.expect('(')
            cond = self.expr()
            self.expect(')')
            return Node('while', line, cond=cond, body=self.statement())
        if kind == 'kw' and val == 'for':             # desugared into a while loop
            self.next()
            self.expect('(')
            init = None if self.accept(';') else self.simple(';')
            cond = Node('num', line, value=1, type='int') if self.peek()[1] == ';' else self.expr()
            self.expect(';')
            step = None if self.peek()[1] == ')' else self.simple(None)
            self.expect(')')
            body = self.statement()
            loop_body = Node('block', line, stmts=[body] + ([step] if step else []))
            loop = Node('while', line, cond=cond, body=loop_body)
            return Node('block', line, stmts=([init] if init else []) + [loop])
        if kind == 'kw' and val == 'shared':
            self.next()
            ty = self.base_type()
            name = self.ident()
            self.expect('[')
            t = self.next()
            if t[0] != 'int':
                raise CompileError(t[2], 'shared array size must be an integer constant')
            self.expect(']')
            self.expect(';')
            return Node('shared', line, type=ty, name=name, size=int(t[1], 0))
        return self.simple(';')

    def simple(self, terminator):
        """Declaration, assignment or expression statement."""
        kind, val, line = self.peek()
        if kind == 'kw' and val in ('int', 'float'):
            ty = self.base_type()
            name = self.ident()
            init = self.expr() if self.accept('=') else None
            node = Node('decl', line, type=ty, name=name, init=init)
        else:
            e = self.expr()
            t = self.peek()
            if t[0] == 'op' and t[1] in ('=', '+=', '-=', '*=', '&=', '|=', '^=', '<<=', '>>='):
                self.next()
                if e.kind not in ('var', 'index'):
                    raise CompileError(line, 'cannot assign to this expression')
                rhs = self.expr()
                if t[1] != '=':                         # x op= e  ->  x = x op e
                    rhs = Node('bin', line, op=t[1][:-1], l=e, r=rhs)
                node = Node('assign', line, target=e, value=rhs)
            else:
                node = Node('expr', line, expr=e)
        if terminator:
            self.expect(terminator)
        return node

    def expr(self, min_prec=1):
        left = self.unary()
        while True:
            kind, op, line = self.peek()
            if kind != 'op' or op not in PREC or PREC[op] < min_prec:
                return left
            self.next()
            right = self.expr(PREC[op] + 1)
            left = Node('bin', line, op=op, l=left, r=right)

    def unary(self):
        kind, val, line = self.peek()
        if kind == 'op' and val in ('-', '!', '~', '+'):
            self.next()
            operand = self.unary()
            return operand if val == '+' else Node('un', line, op=val, e=operand)
        if (kind == 'op' and val == '(' and self.peek(1)[1] in ('int', 'float')
                and self.peek(2)[1] == ')'):
            self.next()
            ty = self.next()[1]
            self.next()
            return Node('cast', line, type=ty, e=self.unary())
        return self.primary()

    def primary(self):
        kind, val, line = self.next()
        if kind == 'int':
            return Node('num', line, value=int(val, 0), type='int')
        if kind == 'float':
            return Node('num', line, value=float(val.rstrip('fF')), type='float')
        if kind == 'op' and val == '(':
            e = self.expr()
            self.expect(')')
            return e
        if kind == 'id':
            if self.accept('('):
                args = []
                if not self.accept(')'):
                    while True:
                        args.append(self.expr())
                        if self.accept(')'):
                            break
                        self.expect(',')
                return Node('call', line, name=val, args=args)
            if self.accept('['):
                idx = self.expr()
                self.expect(']')
                return Node('index', line, name=val, index=idx)
            return Node('var', line, name=val)
        raise CompileError(line, f"unexpected '{val or 'end of file'}'")


# =============================================================================
# 3. Code generator: AST -> Ember assembly text
# =============================================================================
class Sym:
    def __init__(self, kind, type, reg=None, offset=None):
        self.kind, self.type, self.reg, self.offset = kind, type, reg, offset


SPECIALS = {'tid': '%tid', 'ntid': '%ntid', 'wgid': '%wgid', 'nwg': '%nwg', 'lane': '%lane'}
INT_OPS = {'+': 'ADD', '-': 'SUB', '*': 'MUL', '&': 'AND', '|': 'OR', '^': 'XOR',
           '<<': 'SHL', '>>': 'SRA'}
FLOAT_OPS = {'+': 'FADD', '-': 'FSUB', '*': 'FMUL'}
IMM_OPS = {'&': 'ANDI', '|': 'ORI', '^': 'XORI', '<<': 'SHLI', '>>': 'SRAI'}
COMPARE = ('<', '<=', '>', '>=', '==', '!=')


def f32_bits(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


class CodeGen:
    def __init__(self, src_lines):
        self.src = src_lines
        self.out = []
        self.free = set(range(1, 32))       # r0 is the constant zero
        self.temps = set()
        self.scopes = [{}]
        self.nlabel = 0
        self.depth = 0                      # nesting of if/while (SIMT stack use)
        self.shared_top = 0

    # ---- output helpers ------------------------------------------------------------
    def emit(self, text):
        self.out.append(f'        {text}')

    def label(self, name):
        self.out.append(f'{name}:')

    def new_label(self, stem):
        self.nlabel += 1
        return f'{stem}{self.nlabel}'

    def comment(self, node):
        text = self.src[node.line - 1].strip() if node.line <= len(self.src) else ''
        self.out.append(f'        ; {node.line}: {text}')

    def err(self, node, msg):
        raise CompileError(node.line, msg)

    # ---- registers -----------------------------------------------------------------
    def alloc(self, node):
        if not self.free:
            self.err(node, 'out of registers (too many live variables and temporaries)')
        r = min(self.free)
        self.free.remove(r)
        return r

    def temp(self, node):
        r = self.alloc(node)
        self.temps.add(r)
        return r

    def release(self, r):
        if r in self.temps:
            self.temps.remove(r)
            self.free.add(r)

    def target(self, dest, node):
        return dest if dest is not None else self.temp(node)

    # ---- symbols -------------------------------------------------------------------
    def lookup(self, node, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        self.err(node, f"'{name}' is not declared")

    def declare(self, node, name, sym):
        if name in self.scopes[-1]:
            self.err(node, f"'{name}' is already declared in this scope")
        self.scopes[-1][name] = sym

    # ---- types (computed without generating code) -----------------------------------
    def typeof(self, e):
        k = e.kind
        if k == 'num':
            return e.type
        if k == 'var':
            s = self.lookup(e, e.name)
            if s.kind != 'var':
                self.err(e, f"'{e.name}' is an array; index it, e.g. {e.name}[i]")
            return s.type
        if k == 'index':
            return self.lookup(e, e.name).type
        if k == 'call':
            return 'int'
        if k == 'cast':
            return e.type
        if k == 'un':
            return self.typeof(e.e) if e.op == '-' else 'int'
        if e.op in COMPARE or e.op in ('&&', '||'):
            return 'int'
        lt, rt = self.typeof(e.l), self.typeof(e.r)
        return 'float' if 'float' in (lt, rt) else 'int'

    def convert(self, r, have, want, node, dest=None):
        if have == want:
            return r
        d = self.target(dest, node)
        self.emit(f'{"I2F" if want == "float" else "F2I"} r{d}, r{r}')
        self.release(r)
        return d

    # ---- expressions: return (register, type) ------------------------------------------
    def expr(self, e, dest=None):
        k = e.kind
        if k == 'num':
            return self.constant(e, dest)
        if k == 'var':
            s = self.lookup(e, e.name)
            if s.kind != 'var':
                self.err(e, f"'{e.name}' is an array; index it, e.g. {e.name}[i]")
            return s.reg, s.type
        if k == 'index':
            base, imm, space, ty = self.address(e)
            d = self.target(dest, e)
            self.emit(f'{"LDS" if space == "shared" else "LDW"} r{d}, {imm}(r{base})')
            self.release(base)
            return d, ty
        if k == 'call':
            return self.call(e, dest)
        if k == 'cast':
            r, t = self.expr(e.e)
            return self.convert(r, t, e.type, e, dest), e.type
        if k == 'un':
            if e.op == '-' and e.e.kind == 'num':          # fold -constant
                return self.constant(Node('num', e.line, value=-e.e.value, type=e.e.type), dest)
            return self.unary(e, dest)
        return self.binary(e, dest)

    def constant(self, e, dest):
        if e.type == 'int':
            v = e.value
            if not -2**31 <= v < 2**32:
                self.err(e, f'integer constant {v} does not fit in 32 bits')
            bits = v & 0xFFFFFFFF
        else:
            bits = f32_bits(e.value)
        if bits == 0 and dest is None:
            return 0, e.type                        # r0 already holds 0 / 0.0
        d = self.target(dest, e)
        sv = bits - (1 << 32) if bits & 0x80000000 else bits
        if -32768 <= sv <= 32767:
            self.emit(f'ADDI r{d}, r0, {sv}')
        elif bits & 0xFFFF == 0:
            self.emit(f'LUI r{d}, 0x{bits >> 16:x}')
        else:
            self.emit(f'LI r{d}, 0x{bits:08x}')
        return d, e.type

    def small_int(self, e):
        """The value of an int constant expression node, else None."""
        if e.kind == 'num' and e.type == 'int':
            return e.value
        if e.kind == 'un' and e.op == '-' and e.e.kind == 'num' and e.e.type == 'int':
            return -e.e.value
        return None

    def address(self, e):
        """Address of name[index] as (base register, immediate, space, elem type)."""
        s = self.lookup(e, e.name)
        if s.kind == 'var':
            self.err(e, f"'{e.name}' is not an array or pointer")
        if self.typeof(e.index) != 'int':
            self.err(e, 'array index must be an int')
        k = self.small_int(e.index)
        if k is not None:                                   # constant index
            if s.kind == 'ptr' and -8192 <= k < 8192:
                return s.reg, 4 * k, 'global', s.type       # LDW rd, 4k(p)
            if s.kind == 'shared' and 0 <= s.offset + 4 * k < 32768:
                return 0, s.offset + 4 * k, 'shared', s.type
        index, extra = e.index, 0                           # fold a[i + c] into the offset
        if index.kind == 'bin' and index.op == '+' and self.small_int(index.r) is not None:
            c = self.small_int(index.r)
            if -4096 <= c < 4096:
                index, extra = index.l, 4 * c
        i, _ = self.expr(index)
        t = self.temp(e)
        self.emit(f'SHLI r{t}, r{i}, 2')
        self.release(i)
        if s.kind == 'ptr':
            self.emit(f'ADD r{t}, r{s.reg}, r{t}')
            return t, extra, 'global', s.type
        return t, s.offset + extra, 'shared', s.type

    def call(self, e, dest):
        if e.name in SPECIALS:
            if e.args:
                self.err(e, f'{e.name}() takes no arguments')
            d = self.target(dest, e)
            self.emit(f'S2R r{d}, {SPECIALS[e.name]}')
            return d, 'int'
        if e.name == 'atomic_add':
            if len(e.args) != 3 or e.args[0].kind != 'var':
                self.err(e, 'use atomic_add(int_pointer, index, value)')
            s = self.lookup(e, e.args[0].name)
            if s.kind != 'ptr' or s.type != 'int':
                self.err(e, 'atomic_add needs an int* (global memory) argument')
            if self.typeof(e.args[2]) != 'int':
                self.err(e, 'atomic_add adds an int value')
            base, imm, _, _ = self.address(Node('index', e.line, name=e.args[0].name,
                                                index=e.args[1]))
            if imm:
                t = self.temp(e)
                self.emit(f'ADDI r{t}, r{base}, {imm}')
                self.release(base)
                base = t
            v, _ = self.expr(e.args[2])
            d = self.target(dest, e)
            self.emit(f'ATOMADD r{d}, r{base}, r{v}')
            self.release(base)
            self.release(v)
            return d, 'int'
        if e.name == 'barrier':
            self.err(e, 'barrier() is a statement, not a value')
        self.err(e, f"unknown function '{e.name}'")

    def unary(self, e, dest):
        r, t = self.expr(e.e)
        if e.op == '-':
            d = self.target(dest, e)
            if t == 'int':
                self.emit(f'SUB r{d}, r0, r{r}')
            else:                                   # flip the sign bit
                m = self.temp(e)
                self.emit(f'LUI r{m}, 0x8000')
                self.emit(f'XOR r{d}, r{r}, r{m}')
                self.release(m)
            self.release(r)
            return d, t
        if t != 'int':
            self.err(e, f"'{e.op}' needs an int operand")
        d = self.target(dest, e)
        if e.op == '!':
            self.emit(f'SEQ r{d}, r{r}, r0')
        else:                                       # ~x == -x - 1
            m = self.temp(e)
            self.emit(f'SUB r{m}, r0, r{r}')
            self.emit(f'ADDI r{d}, r{m}, -1')
            self.release(m)
        self.release(r)
        return d, 'int'

    def operands(self, e, ty):
        a, at = self.expr(e.l)
        a = self.convert(a, at, ty, e)
        b, bt = self.expr(e.r)
        b = self.convert(b, bt, ty, e)
        return a, b

    def binary(self, e, dest):
        op = e.op
        if op in ('/', '%'):
            self.err(e, f"'{op}' is not supported: Ember v1 has no divide instruction "
                        '(use shifts for powers of two)')
        ty = self.typeof(e)

        # Fused multiply-add: x*y + z  ->  FFMA / MAD (one instruction, one rounding)
        if op == '+':
            for m, z in ((e.l, e.r), (e.r, e.l)):
                if m.kind == 'bin' and m.op == '*' and self.typeof(m) == ty:
                    a, b = self.operands(m, ty)
                    c, ct = self.expr(z)
                    c = self.convert(c, ct, ty, e)
                    d = self.target(dest, e)
                    self.emit(f'{"FFMA" if ty == "float" else "MAD"} r{d}, r{a}, r{b}, r{c}')
                    for r in (a, b, c):
                        self.release(r)
                    return d, ty

        if op in ('&&', '||'):
            a, at = self.expr(e.l)
            b, bt = self.expr(e.r)
            if 'float' in (at, bt):
                self.err(e, f"'{op}' needs int operands")
            ta, tb = self.temp(e), self.temp(e)
            self.emit(f'SLTU r{ta}, r0, r{a}')          # ta = (a != 0)
            self.emit(f'SLTU r{tb}, r0, r{b}')
            d = self.target(dest, e)
            self.emit(f'{"AND" if op == "&&" else "OR"} r{d}, r{ta}, r{tb}')
            for r in (a, b, ta, tb):
                self.release(r)
            return d, 'int'

        if op in COMPARE:
            return self.compare(e, dest)

        if ty == 'float' and op not in FLOAT_OPS:
            self.err(e, f"'{op}' needs int operands")
        # integer operations with a constant right operand use the I-format
        k = self.small_int(e.r)
        if ty == 'int' and k is not None:
            imm_form = None
            if op == '+' and -32768 <= k <= 32767:
                imm_form = ('ADDI', k)
            elif op == '-' and -32767 <= k <= 32768:
                imm_form = ('ADDI', -k)
            elif op in ('&', '|', '^') and 0 <= k <= 0xFFFF:
                imm_form = (IMM_OPS[op], k)
            elif op in ('<<', '>>') and 0 <= k <= 31:
                imm_form = (IMM_OPS[op], k)
            elif op == '*' and k > 0 and k & (k - 1) == 0:    # x * 2^n  ->  x << n
                imm_form = ('SHLI', k.bit_length() - 1)
            if imm_form:
                a, _ = self.expr(e.l)
                d = self.target(dest, e)
                self.emit(f'{imm_form[0]} r{d}, r{a}, {imm_form[1]}')
                self.release(a)
                return d, 'int'
        a, b = self.operands(e, ty)
        d = self.target(dest, e)
        self.emit(f'{(FLOAT_OPS if ty == "float" else INT_OPS)[op]} r{d}, r{a}, r{b}')
        self.release(a)
        self.release(b)
        return d, ty

    def compare(self, e, dest):
        op = e.op
        ty = 'float' if 'float' in (self.typeof(e.l), self.typeof(e.r)) else 'int'
        k = self.small_int(e.r)
        if ty == 'int' and op == '<' and k is not None and -32768 <= k <= 32767:
            a, _ = self.expr(e.l)                       # x < constant  ->  SLTI
            d = self.target(dest, e)
            self.emit(f'SLTI r{d}, r{a}, {k}')
            self.release(a)
            return d, 'int'
        a, b = self.operands(e, ty)
        lt, eq = ('FSLT', 'FSEQ') if ty == 'float' else ('SLT', 'SEQ')
        if op in ('>', '>='):                       # a > b  is  b < a
            a, b, op = b, a, {'>': '<', '>=': '<='}[op]
        d = self.target(dest, e)
        if op == '<':
            self.emit(f'{lt} r{d}, r{a}, r{b}')
        elif op == '==':
            self.emit(f'{eq} r{d}, r{a}, r{b}')
        elif op == '!=':
            t = self.temp(e)
            self.emit(f'{eq} r{t}, r{a}, r{b}')
            self.emit(f'XORI r{d}, r{t}, 1')
            self.release(t)
        elif ty == 'int':                           # a <= b  is  !(b < a)
            t = self.temp(e)
            self.emit(f'SLT r{t}, r{b}, r{a}')
            self.emit(f'XORI r{d}, r{t}, 1')
            self.release(t)
        else:                                       # float a <= b: (a < b) | (a == b), NaN-safe
            t1, t2 = self.temp(e), self.temp(e)
            self.emit(f'FSLT r{t1}, r{a}, r{b}')
            self.emit(f'FSEQ r{t2}, r{a}, r{b}')
            self.emit(f'OR r{d}, r{t1}, r{t2}')
            self.release(t1)
            self.release(t2)
        self.release(a)
        self.release(b)
        return d, 'int'

    # ---- statements -------------------------------------------------------------------
    def stmt(self, s):
        k = s.kind
        if k == 'block':
            self.scopes.append({})
            for x in s.stmts:
                self.stmt(x)
            for sym in self.scopes.pop().values():
                if sym.kind == 'var':
                    self.free.add(sym.reg)
            return
        if k == 'shared':
            size = 4 * s.size
            if s.size <= 0 or self.shared_top + size > 16 * 1024:
                self.err(s, 'shared arrays exceed the 16 KiB of shared memory')
            self.declare(s, s.name, Sym('shared', s.type, offset=self.shared_top))
            self.out.append(f'        ; shared {s.type} {s.name}[{s.size}] at byte offset '
                            f'{self.shared_top}')
            self.shared_top += size
            return
        if k == 'decl':
            self.comment(s)
            reg = self.alloc(s)
            if s.init is not None:
                self.assign_reg(reg, s.type, s.init)
            self.declare(s, s.name, Sym('var', s.type, reg=reg))
            return
        if k == 'assign':
            self.comment(s)
            if s.target.kind == 'var':
                sym = self.lookup(s.target, s.target.name)
                if sym.kind != 'var':
                    self.err(s, f"cannot assign to array '{s.target.name}'")
                self.assign_reg(sym.reg, sym.type, s.value)
            else:
                base, imm, space, ty = self.address(s.target)
                v, vt = self.expr(s.value)
                v = self.convert(v, vt, ty, s)
                self.emit(f'{"STS" if space == "shared" else "STW"} r{v}, {imm}(r{base})')
                self.release(v)
                self.release(base)
            return
        if k == 'expr':
            self.comment(s)
            e = s.expr
            if e.kind == 'call' and e.name == 'barrier':
                if e.args:
                    self.err(e, 'barrier() takes no arguments')
                self.emit('BAR')
            else:
                r, _ = self.expr(e)
                self.release(r)
            return
        if k == 'if':
            self.gen_if(s)
            return
        if k == 'while':
            self.gen_while(s)
            return
        self.err(s, f'cannot compile {k}')

    def assign_reg(self, reg, ty, value):
        r, t = self.expr(value, dest=reg)
        r = self.convert(r, t, ty, value, dest=reg)
        if r != reg:
            self.emit(f'MOV r{reg}, r{r}')
            self.release(r)

    def condition(self, e):
        if self.typeof(e) != 'int':
            self.err(e, 'a condition must be an int expression (compare floats explicitly)')
        r, _ = self.expr(e)
        return r

    def enter(self, s):
        self.depth += 1
        if 2 * self.depth > STACK_DEPTH:            # each level can hold SYNC + DIV entries
            self.err(s, f'if/while nested more than {STACK_DEPTH // 2} deep may overflow '
                        f'the {STACK_DEPTH}-entry SIMT stack')

    def gen_if(self, s):
        #       SSY  join            push {SYNC, join, active}
        #       BZ   c, else_        lanes with c == 0 go to else_ (a DIV entry remembers the rest)
        #       ...then...
        #       SYNC                 pop
        # else_: ...else...
        #       SYNC                 pop
        # join:
        self.comment(s)
        self.enter(s)
        join, other = self.new_label('join'), self.new_label('else')
        c = self.condition(s.cond)
        self.emit(f'SSY {join}')
        self.emit(f'BZ r{c}, {other}')
        self.release(c)
        self.stmt(s.then)
        self.emit('SYNC')
        self.label(other)
        if s.els is not None:
            self.stmt(s.els)
        self.emit('SYNC')
        self.label(join)
        self.depth -= 1

    def gen_while(self, s):
        #       SSY  done            push {SYNC, done, active}
        # top:  c = ...
        #       BZ   c, leave        lanes whose condition is false leave
        #       ...body...
        #       JMP  top
        # leave: SYNC                pop: resume the lanes still looping, or reconverge
        # done:
        self.comment(s)
        self.enter(s)
        top, leave, done = self.new_label('top'), self.new_label('leave'), self.new_label('done')
        self.emit(f'SSY {done}')
        self.label(top)
        c = self.condition(s.cond)
        self.emit(f'BZ r{c}, {leave}')
        self.release(c)
        self.stmt(s.body)
        self.emit(f'JMP {top}')
        self.label(leave)
        self.emit('SYNC')
        self.label(done)
        self.depth -= 1

    def kernel(self, k):
        self.out.append(f'; {k.name}: compiled by emberc from Ember-C')
        self.out.append(f'; args = [{", ".join(n for n, _, _ in k.params)}]')
        if k.params:
            regs = []
            for name, ty, ptr in k.params:
                r = self.alloc(k)
                regs.append(r)
                self.declare(k, name, Sym('ptr' if ptr else 'var', ty, reg=r))
            a = self.temp(k)
            self.emit(f'S2R r{a}, %args')
            for i, ((name, _, _), r) in enumerate(zip(k.params, regs)):
                self.emit(f'LDW r{r}, {4 * i}(r{a})'.ljust(24) + f'; {name}')
            self.release(a)
        self.stmt(k.body)
        self.emit('EXIT')
        return '\n'.join(self.out) + '\n'


def compile_source(src):
    """Ember-C source text -> Ember assembly text."""
    ast = Parser(tokenize(src)).kernel()
    return CodeGen(src.splitlines()).kernel(ast)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='Ember-C to Ember assembly compiler')
    ap.add_argument('source')
    ap.add_argument('-o', '--output')
    ap.add_argument('--ast', action='store_true', help='print the AST instead of assembly')
    ap.add_argument('--tokens', action='store_true', help='print the tokens')
    a = ap.parse_args(argv)
    src = open(a.source).read()
    try:
        if a.tokens:
            for t in tokenize(src):
                print(t)
            return 0
        if a.ast:
            print(Parser(tokenize(src)).kernel())
            return 0
        asm = compile_source(src)
    except CompileError as e:
        print(f'{a.source}:{e.line}: error: {e.msg}', file=sys.stderr)
        return 1
    if a.output:
        with open(a.output, 'w') as f:
            f.write(asm)
    else:
        sys.stdout.write(asm)
    return 0


if __name__ == '__main__':
    sys.exit(main())
