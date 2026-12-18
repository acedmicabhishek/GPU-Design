"""FP32 rules: RNE only, denormals flushed to zero, NaN -> 0x7FC00000,
F2I truncates and saturates, NaN -> 0. Expected bit patterns are worked out by hand
(see the comments) or produced with struct, which is independent of the simulator."""
import random
import struct
import unittest
from fractions import Fraction

from _common import OUT, read_words, run_asm
from ember_sim import (_round_exact, fp_add, fp_f2i, fp_fma, fp_i2f, fp_max, fp_min,
                       fp_mul, fp_seq, fp_slt, fp_sub)


def f(x):
    """Python float -> FP32 bits via struct (C cast, round-to-nearest-even)."""
    return struct.unpack('<I', struct.pack('<f', x))[0]


ONE, TWO, HALF = 0x3F800000, 0x40000000, 0x3F000000
INF, NINF, QNAN = 0x7F800000, 0xFF800000, 0x7FC00000
PZERO, NZERO = 0x00000000, 0x80000000
FLT_MAX, MIN_NORMAL = 0x7F7FFFFF, 0x00800000


class TestRounding(unittest.TestCase):
    def test_simple(self):
        self.assertEqual(fp_add(ONE, TWO), 0x40400000)                 # 3.0
        self.assertEqual(fp_mul(TWO, 0x40400000), 0x40C00000)          # 6.0
        self.assertEqual(fp_sub(ONE, TWO), 0xBF800000)                 # -1.0

    def test_point_one_plus_point_two(self):
        # 0.1f = 13421773 * 2^-27, 0.2f = 13421773 * 2^-26, sum = 40265319 * 2^-27
        # = 10066329.75 * 2^-25 -> rounds to 10066330 = 0x99999A -> 0x3E99999A (= 0.3f)
        self.assertEqual(fp_add(0x3DCCCCCD, 0x3E4CCCCD), 0x3E99999A)

    def test_ties_to_even(self):
        two24 = 0x4B800000                                             # 16777216.0
        # 2^24 + 1 is halfway between 2^24 (even significand) and 2^24 + 2: keep 2^24
        self.assertEqual(fp_add(two24, ONE), two24)
        # (2^24 + 2) + 1 = 2^24 + 3: halfway between ...+2 (odd) and ...+4 (even)
        self.assertEqual(fp_add(0x4B800001, ONE), 0x4B800002)

    def test_overflow_to_infinity(self):
        self.assertEqual(fp_mul(FLT_MAX, TWO), INF)
        self.assertEqual(fp_add(FLT_MAX, FLT_MAX), INF)
        self.assertEqual(fp_mul(FLT_MAX | 0x80000000, TWO), NINF)
        # FLT_MAX + 1.0 is far below half an ulp of FLT_MAX: stays FLT_MAX
        self.assertEqual(fp_add(FLT_MAX, ONE), FLT_MAX)

    def test_nan_results_are_canonical(self):
        self.assertEqual(fp_sub(INF, INF), QNAN)
        self.assertEqual(fp_mul(PZERO, INF), QNAN)
        self.assertEqual(fp_add(0xFFC00001, ONE), QNAN)    # any NaN input -> 0x7FC00000
        self.assertEqual(fp_add(0x7F800001, ONE), QNAN)    # signalling NaN too
        self.assertEqual(fp_fma(INF, PZERO, ONE), QNAN)

    def test_denormal_inputs_flushed(self):
        self.assertEqual(fp_add(0x00000001, PZERO), PZERO)
        self.assertEqual(fp_add(0x007FFFFF, 0x007FFFFF), PZERO)   # would be 2^-126-ish
        # 0x00400000 = 2^-127; times 2^126 would be 0.5, but the input is flushed first
        self.assertEqual(fp_mul(0x00400000, 0x7E800000), PZERO)
        self.assertEqual(fp_mul(0x80400000, ONE), NZERO)          # sign kept

    def test_denormal_outputs_flushed(self):
        self.assertEqual(fp_mul(MIN_NORMAL, HALF), PZERO)          # 2^-127 -> 0
        self.assertEqual(fp_mul(MIN_NORMAL | 0x80000000, HALF), NZERO)
        self.assertEqual(fp_mul(0x01000000, HALF), MIN_NORMAL)     # 2^-126 survives
        self.assertEqual(fp_sub(0x00800001, MIN_NORMAL), PZERO)    # difference is denormal

    def test_signed_zero(self):
        self.assertEqual(fp_add(ONE, 0xBF800000), PZERO)           # x + (-x) = +0
        self.assertEqual(fp_add(NZERO, NZERO), NZERO)
        self.assertEqual(fp_sub(PZERO, PZERO), PZERO)
        self.assertEqual(fp_fma(ONE, NZERO, NZERO), NZERO)         # -0 + -0
        self.assertEqual(fp_fma(ONE, ONE, 0xBF800000), PZERO)

    def test_fma_single_rounding(self):
        a = 0x3F800800                     # 1 + 2^-12
        c = 0xBF801000                     # -(1 + 2^-11)
        # a*a = 1 + 2^-11 + 2^-24 exactly; FFMA keeps the 2^-24 -> 0x33800000
        self.assertEqual(fp_fma(a, a, c), 0x33800000)
        # FMUL rounds a*a first: 2^-24 is exactly half an ulp of 1.0, ties to even
        # gives 1 + 2^-11, and the FADD then cancels to zero
        self.assertEqual(fp_add(fp_mul(a, a), c), PZERO)

    def test_fma_overflow_and_underflow(self):
        self.assertEqual(fp_fma(FLT_MAX, TWO, PZERO), INF)
        self.assertEqual(fp_fma(MIN_NORMAL, HALF, PZERO), PZERO)
        self.assertEqual(fp_fma(FLT_MAX, TWO, FLT_MAX | 0x80000000), FLT_MAX)  # exact

    def test_round_exact_matches_c_cast(self):
        # our exact rounding routine must agree with the C double->float cast
        rng = random.Random(1)
        for _ in range(3000):
            x = rng.uniform(-1, 1) * 2.0 ** rng.randint(-120, 120)
            self.assertEqual(_round_exact(Fraction(x)), f(x), x)

    def test_random_add_mul_against_exact(self):
        rng = random.Random(2)
        for _ in range(2000):
            a = f(rng.uniform(-1, 1) * 2.0 ** rng.randint(-60, 60))
            b = f(rng.uniform(-1, 1) * 2.0 ** rng.randint(-60, 60))
            fa = struct.unpack('<f', struct.pack('<I', a))[0]
            fb = struct.unpack('<f', struct.pack('<I', b))[0]
            self.assertEqual(fp_add(a, b), _round_exact(Fraction(fa) + Fraction(fb)))
            self.assertEqual(fp_mul(a, b), _round_exact(Fraction(fa) * Fraction(fb)))


class TestConversions(unittest.TestCase):
    def test_f2i(self):
        self.assertEqual(fp_f2i(f(3.7)), 3)
        self.assertEqual(fp_f2i(f(-3.7)), 0xFFFFFFFD)              # -3: toward zero
        self.assertEqual(fp_f2i(f(-0.5)), 0)
        self.assertEqual(fp_f2i(0x4F000000), 0x7FFFFFFF)            # 2^31 saturates
        self.assertEqual(fp_f2i(0xCF000000), 0x80000000)            # -2^31 is exact
        self.assertEqual(fp_f2i(f(1e10)), 0x7FFFFFFF)
        self.assertEqual(fp_f2i(f(-1e10)), 0x80000000)
        self.assertEqual(fp_f2i(INF), 0x7FFFFFFF)
        self.assertEqual(fp_f2i(NINF), 0x80000000)
        self.assertEqual(fp_f2i(QNAN), 0)
        self.assertEqual(fp_f2i(0xFFFFFFFF), 0)                     # negative NaN too
        self.assertEqual(fp_f2i(0x4EFFFFFF), 2147483520)            # largest float < 2^31

    def test_i2f(self):
        self.assertEqual(fp_i2f(16777217), 0x4B800000)              # tie -> even (2^24)
        self.assertEqual(fp_i2f(16777219), 0x4B800002)              # tie -> even (2^24+4)
        self.assertEqual(fp_i2f(0xFFFFFFFF), 0xBF800000)            # -1
        self.assertEqual(fp_i2f(0x7FFFFFFF), 0x4F000000)            # rounds up to 2^31
        self.assertEqual(fp_i2f(0x80000000), 0xCF000000)            # -2^31
        self.assertEqual(fp_i2f(0), PZERO)


class TestMinMaxCompare(unittest.TestCase):
    def test_min_max(self):
        self.assertEqual(fp_min(0xBF800000, TWO), 0xBF800000)
        self.assertEqual(fp_max(0xBF800000, TWO), TWO)
        self.assertEqual(fp_min(QNAN, ONE), ONE)                    # NaN loses
        self.assertEqual(fp_max(ONE, QNAN), ONE)
        self.assertEqual(fp_min(QNAN, 0xFFC12345), QNAN)            # both NaN -> canonical
        self.assertEqual(fp_min(NZERO, PZERO), NZERO)               # -0 < +0 here
        self.assertEqual(fp_max(NZERO, PZERO), PZERO)
        self.assertEqual(fp_min(0x00000005, ONE), PZERO)            # denormal flushed

    def test_compare(self):
        self.assertEqual(fp_slt(ONE, TWO), 1)
        self.assertEqual(fp_slt(TWO, ONE), 0)
        self.assertEqual(fp_slt(QNAN, ONE), 0)
        self.assertEqual(fp_slt(ONE, QNAN), 0)
        self.assertEqual(fp_slt(NZERO, PZERO), 0)                   # -0 == +0
        self.assertEqual(fp_seq(NZERO, PZERO), 1)
        self.assertEqual(fp_seq(QNAN, QNAN), 0)
        self.assertEqual(fp_seq(0x00000001, PZERO), 1)              # denormal == 0
        self.assertEqual(fp_slt(NINF, FLT_MAX | 0x80000000), 1)


class TestFpInKernels(unittest.TestCase):
    def test_fp_instructions_through_the_pipeline(self):
        src = '''
        S2R   r1, %args
        LDW   r2, 0(r1)           ; out
        LI    r3, 0x3F800800      ; 1 + 2^-12
        LI    r4, 0xBF801000      ; -(1 + 2^-11)
        FFMA  r5, r3, r3, r4
        STW   r5, 0(r2)
        FMUL  r6, r3, r3
        FADD  r6, r6, r4
        STW   r6, 4(r2)
        ADDI  r7, r0, -7
        I2F   r8, r7
        STW   r8, 8(r2)
        LUI   r9, 0xC060          ; -3.5
        F2I   r10, r9
        STW   r10, 12(r2)
        LUI   r11, 0x7F80         ; +inf
        FSUB  r12, r11, r11       ; NaN
        STW   r12, 16(r2)
        FSLT  r13, r12, r3        ; NaN < x is false
        STW   r13, 20(r2)
        EXIT
'''
        sim = run_asm(src)
        self.assertEqual(sim.error_code, 0, sim.fault)
        self.assertEqual(read_words(sim, OUT, 6),
                         [0x33800000, 0, 0xC0E00000, 0xFFFFFFFD, QNAN, 0])


if __name__ == '__main__':
    unittest.main()
