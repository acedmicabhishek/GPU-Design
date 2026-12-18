"""emberc: language features, generated control-flow patterns, and error messages."""
import random
import struct
import unittest

import _common  # noqa: F401
from emberc import CompileError, Parser, compile_source, tokenize
from ember_rt import Device, SimBackend

MASK = 0xFFFFFFFF


def s32(x):
    x &= MASK
    return x - (1 << 32) if x & 0x80000000 else x


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def run(src, args, num_wg=1, wg_size=8):
    dev = Device(SimBackend())
    resolved = [dev.alloc_i32(a) if isinstance(a, list) else a for a in args]
    dev.run(dev.load_kernel(compile_source(src)), num_wg, wg_size, resolved)
    return dev, resolved


class TestFrontEnd(unittest.TestCase):
    def test_tokens(self):
        toks = tokenize('x += 0x1F; // c\n y = 2.5f;')
        self.assertEqual([t[1] for t in toks],
                         ['x', '+=', '0x1F', ';', 'y', '=', '2.5f', ';', ''])
        self.assertEqual(toks[4][2], 2)                       # line numbers

    def test_ast_shape(self):
        ast = Parser(tokenize('kernel void k(int* o) { o[0] = 1 + 2 * 3; }')).kernel()
        stmt = ast.body.stmts[0]
        self.assertEqual(stmt.kind, 'assign')
        self.assertEqual((stmt.value.op, stmt.value.r.op), ('+', '*'))   # precedence

    def test_if_else_pattern(self):
        asm = compile_source('kernel void k(int* o) { if (tid() < 3) o[0] = 1; else o[0] = 2; }')
        ops = [l.split()[0] for l in asm.splitlines() if l.startswith('        ') and
               not l.strip().startswith(';')]
        i = ops.index('SSY')
        self.assertEqual(ops[i + 1], 'BZ')
        self.assertEqual(ops.count('SYNC'), 2)

    def test_while_pattern(self):
        asm = compile_source('kernel void k(int n) { while (n > 0) { n = n - 1; } }')
        body = [l.strip() for l in asm.splitlines()]
        self.assertTrue(any(l.startswith('SSY done') for l in body))
        self.assertTrue(any(l.startswith('JMP top') for l in body))
        self.assertTrue(any(l.startswith('BZ') and 'leave' in l for l in body))

    def test_fma_contraction(self):
        asm = compile_source('kernel void k(float* a) { float x = a[0]; x = x + a[1] * a[2]; '
                             'a[3] = x; }')
        self.assertIn('FFMA', asm)
        self.assertNotIn('FMUL', asm)


class TestSemantics(unittest.TestCase):
    INT_SRC = '''
kernel void ops(int* x, int* y, int* out) {
    int i = tid();
    int a = x[i];
    int b = y[i];
    int base = i * 16;
    out[base + 0] = a + b;
    out[base + 1] = a - b;
    out[base + 2] = a * b;
    out[base + 3] = a & b;
    out[base + 4] = a | b;
    out[base + 5] = a ^ b;
    out[base + 6] = a << (b & 31);
    out[base + 7] = a >> (b & 31);
    out[base + 8] = a < b;
    out[base + 9] = a <= b;
    out[base + 10] = a > b;
    out[base + 11] = a >= b;
    out[base + 12] = (a == b) + 2 * (a != b);
    out[base + 13] = -a + ~b;
    out[base + 14] = !a + (a && b) * 2 + (a || b) * 4;
    out[base + 15] = a * 3 + 70000 - 5;
}
'''

    def expect_int(self, a, b):
        sa, sb = s32(a), s32(b)
        return [x & MASK for x in (
            sa + sb, sa - sb, sa * sb, a & b, a | b, a ^ b, a << (b & 31), sa >> (b & 31),
            int(sa < sb), int(sa <= sb), int(sa > sb), int(sa >= sb),
            int(sa == sb) + 2 * int(sa != sb), -sa + ~sb,
            int(not sa) + int(bool(sa and sb)) * 2 + int(bool(sa or sb)) * 4,
            sa * 3 + 70000 - 5)]

    def test_integer_operators(self):
        rng = random.Random(5)
        for _ in range(4):
            xs = [rng.choice([0, 1, -1, 7, rng.getrandbits(32)]) & MASK for _ in range(8)]
            ys = [rng.choice([0, 1, -1, 7, rng.getrandbits(32)]) & MASK for _ in range(8)]
            xs[0] = ys[0] = 5                                 # an equal pair
            dev, (_, _, out) = run(self.INT_SRC, [xs, ys, [0] * 128])
            got = dev.read_u32(out, 128)
            for i in range(8):
                self.assertEqual(got[16 * i:16 * i + 16], self.expect_int(xs[i], ys[i]), i)

    def test_float_operators_and_casts(self):
        src = '''
kernel void f(float* x, float* y, float* out, int* iout) {
    int i = tid();
    float a = x[i];
    float b = y[i];
    out[i * 4 + 0] = a + b * 2.0;
    out[i * 4 + 1] = a * b - 0.5;
    out[i * 4 + 2] = -a;
    out[i * 4 + 3] = (float)i + 0.25;
    iout[i * 4 + 0] = a < b;
    iout[i * 4 + 1] = a <= b;
    iout[i * 4 + 2] = a != b;
    iout[i * 4 + 3] = (int)(a * 10.0);
}
'''
        xs = [1.5, -2.0, 0.0, 3.25, 7.0, -0.5, 100.0, 2.0]
        ys = [2.0, -2.0, 1.0, -3.0, 7.0, 0.5, -100.0, 2.5]
        dev = Device(SimBackend())
        px, py = dev.alloc_f32(xs), dev.alloc_f32(ys)
        po, pi = dev.alloc(128), dev.alloc(128)
        dev.run(dev.load_kernel(compile_source(src)), 1, 8, [px, py, po, pi])
        fo, io = dev.read_f32(po, 32), dev.read_i32(pi, 32)
        for i, (a, b) in enumerate(zip(xs, ys)):
            self.assertEqual(fo[4 * i:4 * i + 4],
                             [f32(a + b * 2.0), f32(a * b - 0.5), -a, i + 0.25], i)
            self.assertEqual(io[4 * i:4 * i + 4],
                             [int(a < b), int(a <= b), int(a != b), int(a * 10.0)], i)

    def test_shared_memory_and_barrier(self):
        # reverse the workgroup's values through shared memory
        src = '''
kernel void rev(int* data) {
    shared int buf[64];
    int t = tid();
    int n = ntid();
    int g = wgid() * n + t;
    buf[t] = data[g];
    barrier();
    data[g] = buf[n - 1 - t];
}
'''
        vals = list(range(100, 164))
        dev, (p,) = run(src, [vals], num_wg=2, wg_size=32)
        got = dev.read_i32(p, 64)
        self.assertEqual(got, vals[:32][::-1] + vals[32:][::-1])

    def test_nested_loops_and_ifs(self):
        src = '''
kernel void k(int* out) {
    int t = tid();
    int total = 0;
    for (int i = 0; i < t; i += 1) {
        int j = 0;
        while (j <= i) {
            if ((i + j) & 1) { total += 1; } else { total += 10; }
            j += 1;
        }
    }
    out[t] = total;
}
'''
        dev, (p,) = run(src, [[0] * 16], wg_size=16)
        exp = []
        for t in range(16):
            tot = 0
            for i in range(t):
                for j in range(i + 1):
                    tot += 1 if (i + j) & 1 else 10
            exp.append(tot)
        self.assertEqual(dev.read_i32(p, 16), exp)

    def test_atomic_add_returns_old_value(self):
        src = '''
kernel void k(int* counter, int* out) {
    out[tid()] = atomic_add(counter, 0, tid() + 1);
}
'''
        dev, (c, o) = run(src, [[10], [0] * 8])
        self.assertEqual(dev.read_i32(o, 8), [10, 11, 13, 16, 20, 25, 31, 38])
        self.assertEqual(dev.read_i32(c, 1), [46])


class TestErrors(unittest.TestCase):
    def error(self, src):
        with self.assertRaises(CompileError) as cm:
            compile_source(src)
        return cm.exception

    def test_messages_and_lines(self):
        e = self.error('kernel void k(int* o) {\n  o[0] = 7 / 2;\n}')
        self.assertEqual(e.line, 2)
        self.assertIn('no divide instruction', e.msg)
        self.assertIn("'q' is not declared", self.error('kernel void k() { q = 1; }').msg)
        self.assertIn('condition must be an int',
                      self.error('kernel void k(float x) { if (x) { } }').msg)
        self.assertIn("expected ';'", self.error('kernel void k() { int x = 1 }').msg)
        self.assertIn('already declared', self.error('kernel void k() { int a; int a; }').msg)
        self.assertIn('needs int operands',
                      self.error('kernel void k(float x) { float y = x & 1; }').msg)
        self.assertIn('exceed the 16 KiB',
                      self.error('kernel void k() { shared int s[5000]; }').msg)

    def test_nesting_limit(self):
        src = 'kernel void k(int x) {' + ' if (x) {' * 9 + ' x = 1; ' + '}' * 9 + '}'
        self.assertIn('SIMT stack', self.error(src).msg)
        ok = 'kernel void k(int x) {' + ' if (x) {' * 8 + ' x = 1; ' + '}' * 8 + '}'
        compile_source(ok)

    def test_register_pressure(self):
        decls = ' '.join(f'int v{i} = {i};' for i in range(40))
        self.assertIn('out of registers', self.error(f'kernel void k() {{ {decls} }}').msg)


if __name__ == '__main__':
    unittest.main()
