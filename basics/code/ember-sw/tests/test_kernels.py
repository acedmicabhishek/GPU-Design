"""End-to-end: host runtime -> simulator backend -> kernels in kernels/."""
import random
import struct
import unittest

from _common import read_text
from emberc import compile_source
from ember_rt import Device, SimBackend


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def collatz_steps(x):
    n = 0
    while x > 1:
        x = 3 * x + 1 if x & 1 else x >> 1
        n += 1
    return n


class KernelTest(unittest.TestCase):
    def setUp(self):
        self.dev = Device(SimBackend())
        self.rng = random.Random(42)

    def kernel(self, name):
        src = read_text(name)
        if name.endswith('.ec'):
            src = compile_source(src)
        return self.dev.load_kernel(src)


class TestVadd(KernelTest):
    def run_vadd(self, kname, n, wg_size):
        dev = self.dev
        a = [f32(self.rng.uniform(-100, 100)) for _ in range(n)]
        b = [f32(self.rng.uniform(-100, 100)) for _ in range(n)]
        pa, pb, pc = dev.alloc_f32(a), dev.alloc_f32(b), dev.alloc_f32([-1.0] * (n + 8))
        num_wg = (n + wg_size - 1) // wg_size
        dev.run(self.kernel(kname), num_wg, wg_size, [pa, pb, pc, n])
        out = dev.read_f32(pc, n + 8)
        self.assertEqual(out[:n], [f32(x + y) for x, y in zip(a, b)])
        self.assertEqual(out[n:], [-1.0] * 8)            # nothing written past the end
        return dev.last_cycles

    def test_vadd_asm(self):
        for n, wg in ((1, 8), (8, 8), (100, 32), (1000, 64), (257, 16)):
            self.run_vadd('vadd.s', n, wg)

    def test_vadd_compiled(self):
        for n, wg in ((5, 8), (100, 32), (513, 64)):
            self.run_vadd('vadd.ec', n, wg)


class TestReduce(KernelTest):
    def test_reduce(self):
        dev = self.dev
        k = self.kernel('reduce.s')
        for n, wg in ((1, 8), (64, 64), (1000, 64), (777, 32), (100, 16), (50, 8)):
            vals = [self.rng.randint(-10**6, 10**6) for _ in range(n)]
            nwg = (n + wg - 1) // wg
            pin, part, tot = dev.alloc_i32(vals), dev.alloc(4 * nwg), dev.alloc_i32([0])
            dev.run(k, nwg, wg, [pin, n, part, tot])
            self.assertEqual(dev.read_i32(tot, 1)[0], sum(vals))
            self.assertEqual(dev.read_i32(part, nwg),
                             [sum(vals[w * wg:(w + 1) * wg]) for w in range(nwg)])


class TestMatmul(KernelTest):
    def matrices(self, n):
        # small integers: every product and sum is exact in FP32
        A = [float(self.rng.randint(-8, 8)) for _ in range(n * n)]
        B = [float(self.rng.randint(-8, 8)) for _ in range(n * n)]
        C = [sum(A[r * n + k] * B[k * n + c] for k in range(n))
             for r in range(n) for c in range(n)]
        return A, B, C

    def test_simple_matmul(self):
        dev = self.dev
        k = self.kernel('matmul.s')
        for n in (8, 16, 24):
            A, B, C = self.matrices(n)
            pa, pb, pc = dev.alloc_f32(A), dev.alloc_f32(B), dev.alloc(4 * n * n)
            dev.run(k, n, n, [pa, pb, pc, n])
            self.assertEqual(dev.read_f32(pc, n * n), C)

    def test_tiled_matmul_compiled(self):
        dev = self.dev
        k = self.kernel('matmul_tiled.ec')
        for n, shift in ((8, 0), (16, 1), (32, 2)):
            A, B, C = self.matrices(n)
            pa, pb, pc = dev.alloc_f32(A), dev.alloc_f32(B), dev.alloc(4 * n * n)
            dev.run(k, (n // 8) ** 2, 64, [pa, pb, pc, n, shift])
            self.assertEqual(dev.read_f32(pc, n * n), C)

    def test_tiled_uses_fewer_dram_requests(self):
        dev = self.dev
        n = 32
        A, B, C = self.matrices(n)
        pa, pb = dev.alloc_f32(A), dev.alloc_f32(B)
        p1, p2 = dev.alloc(4 * n * n), dev.alloc(4 * n * n)
        dev.run(self.kernel('matmul.s'), n, n, [pa, pb, p1, n])
        simple = dict(dev.be.sim.stats)
        dev.run(self.kernel('matmul_tiled.ec'), (n // 8) ** 2, 64, [pa, pb, p2, n, 2])
        tiled = dict(dev.be.sim.stats)
        self.assertEqual(dev.read_f32(p1, n * n), dev.read_f32(p2, n * n))
        self.assertLess(tiled['global_requests'] * 2, simple['global_requests'])


class TestCompiledKernels(KernelTest):
    def test_histogram(self):
        dev = self.dev
        data = [self.rng.randint(0, 10**6) for _ in range(700)]
        pd, pb = dev.alloc_i32(data), dev.alloc_i32([0] * 16)
        dev.run(self.kernel('histogram.ec'), 11, 64, [pd, len(data), pb, 15])
        expect = [0] * 16
        for d in data:
            expect[d & 15] += 1
        self.assertEqual(dev.read_i32(pb, 16), expect)

    def test_collatz_divergence(self):
        dev = self.dev
        starts = [self.rng.randint(1, 1000) for _ in range(100)]
        ps, pst = dev.alloc_i32(starts), dev.alloc(400)
        dev.run(self.kernel('collatz.ec'), 4, 32, [ps, pst, len(starts)])
        self.assertEqual(dev.read_i32(pst, 100), [collatz_steps(x) for x in starts])
        self.assertGreater(dev.be.sim.stats['divergent_branches'], 50)

    def test_checked_in_assembly_is_up_to_date(self):
        for name in ('vadd', 'histogram', 'collatz', 'matmul_tiled'):
            self.assertEqual(compile_source(read_text(f'{name}.ec')),
                             read_text(f'{name}_ec.s'), name)


if __name__ == '__main__':
    unittest.main()
