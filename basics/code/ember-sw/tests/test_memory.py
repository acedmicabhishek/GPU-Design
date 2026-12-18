"""ATOMADD ordering and atomicity, shared memory banking, global memory interface."""
import unittest

from _common import OUT, read_words, run_asm
from ember_sim import EmberSim

COUNTER = 0x30000


class TestAtomics(unittest.TestCase):
    def test_lane_order_within_a_warp(self):
        # every lane adds (lane + 1) to the same word; lanes are served 0, 1, 2, ...
        src = '''
        S2R   r1, %tid
        S2R   r2, %args
        LDW   r3, 4(r2)           ; counter address
        LDW   r2, 0(r2)           ; out
        ADDI  r4, r1, 1
        ATOMADD r5, r3, r4        ; r5 = old value
        SHLI  r6, r1, 2
        ADD   r6, r2, r6
        STW   r5, 0(r6)
        EXIT
'''
        sim = run_asm(src, args=(OUT, COUNTER), init={COUNTER: [100]})
        self.assertEqual(sim.error_code, 0, sim.fault)
        old = read_words(sim, OUT, 8)
        self.assertEqual(old, [100, 101, 103, 106, 110, 115, 121, 128])
        self.assertEqual(sim.read_word(COUNTER), 100 + 36)

    def test_unique_tickets_across_workgroups(self):
        # 16 workgroups x 64 threads each take a ticket: all tickets must be distinct
        src = '''
        S2R   r1, %wgid
        S2R   r2, %ntid
        S2R   r3, %tid
        MAD   r4, r1, r2, r3
        S2R   r5, %args
        LDW   r6, 4(r5)
        ADDI  r7, r0, 1
        ATOMADD r8, r6, r7
        LDW   r5, 0(r5)
        SHLI  r9, r4, 2
        ADD   r5, r5, r9
        STW   r8, 0(r5)
        EXIT
'''
        sim = run_asm(src, num_wg=16, wg_size=64, args=(OUT, COUNTER), schedule='random')
        self.assertEqual(sim.error_code, 0, sim.fault)
        self.assertEqual(sim.read_word(COUNTER), 1024)
        self.assertEqual(sorted(read_words(sim, OUT, 1024)), list(range(1024)))
        self.assertEqual(sim.stats['atomics'], 1024)

    def test_inactive_lanes_do_not_add(self):
        src = '''
        S2R   r1, %tid
        S2R   r2, %args
        LDW   r3, 4(r2)
        ANDI  r4, r1, 1
        SSY   j
        BZ    r4, s               ; even lanes skip
        ATOMADD r0, r3, r1        ; odd lanes add their tid; old value discarded
        SYNC
s:      SYNC
j:      EXIT
'''
        sim = run_asm(src, args=(OUT, COUNTER))
        self.assertEqual(sim.read_word(COUNTER), 1 + 3 + 5 + 7)

    def test_wraps_at_32_bits(self):
        src = '''
        S2R   r2, %args
        LDW   r3, 4(r2)
        ADDI  r4, r0, 1
        ATOMADD r5, r3, r4
        EXIT
'''
        sim = run_asm(src, args=(OUT, COUNTER), init={COUNTER: [0xFFFFFFFC]})
        self.assertEqual(sim.read_word(COUNTER), 4)          # 0xFFFFFFFC + 8 wraps to 4


class TestSharedMemory(unittest.TestCase):
    def passes(self, stride_words, broadcast=False):
        src = f'''
        S2R   r1, %tid
        {'MOV   r2, r0' if broadcast else f'ADDI  r3, r0, {4 * stride_words}'}
        {'' if broadcast else 'MUL   r2, r1, r3'}
        LDS   r4, 0(r2)
        EXIT
'''
        sim = run_asm(src)
        self.assertEqual(sim.error_code, 0, sim.fault)
        return sim.stats['shared_passes']

    def test_bank_conflicts(self):
        self.assertEqual(self.passes(1), 1)       # consecutive words: 8 different banks
        self.assertEqual(self.passes(2), 2)       # stride 2: banks 0,2,4,6 twice each
        self.assertEqual(self.passes(8), 8)       # stride 8: all lanes in bank 0
        self.assertEqual(self.passes(9), 1)       # odd stride: conflict-free
        self.assertEqual(self.passes(0, broadcast=True), 1)   # same word: broadcast

    def test_shared_is_private_to_a_workgroup(self):
        src = '''
        S2R   r1, %wgid
        S2R   r2, %tid
        SHLI  r3, r2, 2
        LDS   r4, 0(r3)           ; fresh workgroup: starts at zero
        ADD   r4, r4, r1
        ADDI  r4, r4, 1
        STS   r4, 0(r3)
        LDS   r5, 0(r3)
        S2R   r6, %args
        LDW   r6, 0(r6)
        SHLI  r7, r1, 5
        ADD   r6, r6, r7
        ADD   r6, r6, r3
        STW   r5, 0(r6)
        EXIT
'''
        sim = run_asm(src, num_wg=8)
        for wg in range(8):
            self.assertEqual(read_words(sim, OUT + 32 * wg, 8), [wg + 1] * 8)


class TestGlobalMemoryInterface(unittest.TestCase):
    def test_host_byte_access(self):
        sim = EmberSim()
        sim.mem_write(0x1001, b'\x11\x22\x33\x44\x55')
        self.assertEqual(sim.mem_read(0x1000, 8), b'\x00\x11\x22\x33\x44\x55\x00\x00')
        self.assertEqual(sim.read_word(0x1004), 0x5544)            # little-endian
        sim.write_word(0x2000, 0xA1B2C3D4)
        self.assertEqual(sim.mem_read(0x2001, 2), b'\xc3\xb2')

    def test_coalescing_statistic(self):
        # 8 lanes reading 8 consecutive words starting on a 64-byte line: 1 request;
        # a 64-byte stride touches 8 different lines: 8 requests
        for stride, expected in ((4, 1), (64, 8), (0, 1)):
            src = f'''
        S2R   r1, %tid
        ADDI  r2, r0, {stride}
        MUL   r2, r1, r2
        LDW   r3, 0x4000(r2)
        EXIT
'''
            sim = run_asm(src)
            self.assertEqual(sim.stats['global_requests'], expected, stride)


if __name__ == '__main__':
    unittest.main()
