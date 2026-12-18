"""SIMT stack semantics (SSY / BZ / BNZ / SYNC), barriers, EXIT and error codes."""
import unittest

from _common import OUT, read_words, run_asm
from ember_sim import (CONFIG, ERROR_CODE, STATUS, STATUS_DONE, STATUS_ERROR,
                       EmberSim)

# Every test program stores one word per thread at OUT + tid*4 (args[0] = OUT).
PROLOGUE = '''
        S2R   r1, %tid
        S2R   r2, %args
        LDW   r2, 0(r2)
        SHLI  r3, r1, 2
        ADD   r2, r2, r3          ; r2 = &out[tid]
'''


class TestDivergence(unittest.TestCase):
    def test_if_else(self):
        src = PROLOGUE + '''
        ANDI  r5, r1, 1           ; odd?
        SSY   join
        BZ    r5, else_           ; even lanes jump to else_
        ADDI  r6, r1, 100         ; odd:  100 + tid
        SYNC
else_:  ADDI  r6, r1, 200         ; even: 200 + tid
        SYNC
join:   STW   r6, 0(r2)
        EXIT
'''
        sim = run_asm(src, trace=True)
        self.assertEqual(sim.error_code, 0, sim.fault)
        self.assertEqual(read_words(sim, OUT, 8), [200, 101, 202, 103, 204, 105, 206, 107])
        self.assertEqual(sim.stats['divergent_branches'], 1)
        # the taken path (even lanes, mask 0x55) runs first, then the odd lanes (0xAA)
        masks = [e.mask for e in sim.trace if e.word >> 26 == 0x10]   # the two ADDIs
        self.assertEqual(masks, [0x55, 0xAA])
        # the STW after join runs with all 8 lanes again
        self.assertEqual([e.mask for e in sim.trace if e.word >> 26 == 0x31], [0xFF])

    def test_uniform_branch_pushes_nothing(self):
        src = PROLOGUE + '''
        ADDI  r5, r0, 1
        SSY   join
        BZ    r5, else_           ; no lane has r5 == 0: uniform not taken
        ADDI  r6, r0, 7
        SYNC
else_:  ADDI  r6, r0, 9
        SYNC
join:   STW   r6, 0(r2)
        EXIT
'''
        sim = run_asm(src)
        self.assertEqual(read_words(sim, OUT, 8), [7] * 8)
        self.assertEqual(sim.stats['divergent_branches'], 0)
        self.assertEqual(sim.stats['max_stack'], 1)          # only the SSY entry

    def test_nested_if(self):
        # out = tid < 4 ? (tid < 2 ? 1 : 2) : (tid < 6 ? 3 : 4)
        src = PROLOGUE + '''
        SLTI  r5, r1, 4
        SSY   j1
        BZ    r5, e1
        SLTI  r7, r1, 2
        SSY   j2
        BZ    r7, e2
        ADDI  r6, r0, 1
        SYNC
e2:     ADDI  r6, r0, 2
        SYNC
j2:     SYNC
e1:     SLTI  r7, r1, 6
        SSY   j3
        BZ    r7, e3
        ADDI  r6, r0, 3
        SYNC
e3:     ADDI  r6, r0, 4
        SYNC
j3:     SYNC
j1:     STW   r6, 0(r2)
        EXIT
'''
        sim = run_asm(src)
        self.assertEqual(sim.error_code, 0, sim.fault)
        self.assertEqual(read_words(sim, OUT, 8), [1, 1, 2, 2, 3, 3, 4, 4])
        self.assertEqual(sim.stats['divergent_branches'], 3)
        self.assertEqual(sim.stats['max_stack'], 4)          # SYNC, DIV, SYNC, DIV

    def test_loop_with_per_lane_exit(self):
        # The spec's loop pattern: lane t iterates t + 1 times.
        src = PROLOGUE + '''
        ADDI  r6, r1, 1           ; iterations left
        MOV   r7, r0              ; count
        SSY   done
loop:   ADDI  r7, r7, 1
        ADDI  r6, r6, -1
        BNZ   r6, loop            ; lanes with r6 != 0 iterate
        SYNC
done:   STW   r7, 0(r2)
        EXIT
'''
        sim = run_asm(src)
        self.assertEqual(sim.error_code, 0, sim.fault)
        self.assertEqual(read_words(sim, OUT, 8), [1, 2, 3, 4, 5, 6, 7, 8])
        # one lane leaves per iteration: 7 DIV entries on top of the SYNC entry
        self.assertEqual(sim.stats['max_stack'], 8)
        self.assertEqual(sim.stats['divergent_branches'], 7)

    def test_while_pattern_used_by_emberc(self):
        # SSY done / top: cond / BZ c, leave / body / JMP top / leave: SYNC / done:
        src = PROLOGUE + '''
        ADDI  r6, r1, 0           ; n = tid
        MOV   r7, r0
        SSY   done
top:    SLT   r8, r0, r6          ; 0 < n
        BZ    r8, leave
        ADDI  r7, r7, 3
        ADDI  r6, r6, -1
        JMP   top
leave:  SYNC
done:   STW   r7, 0(r2)
        EXIT
'''
        sim = run_asm(src)
        self.assertEqual(sim.error_code, 0, sim.fault)
        self.assertEqual(read_words(sim, OUT, 8), [3 * t for t in range(8)])
        self.assertEqual(sim.stats['max_stack'], 2)          # never deeper than SYNC + DIV

    def test_sixteen_entries_fit(self):
        src = PROLOGUE + '''
        ADDI  r5, r0, 16
''' + '        SSY   pop\n' * 16 + '''
pop:    BZ    r5, out             ; uniform
        ADDI  r5, r5, -1
        SYNC                      ; returns to pop
out:    STW   r5, 0(r2)
        EXIT
'''
        sim = run_asm(src)
        self.assertEqual(sim.error_code, 0, sim.fault)
        self.assertEqual(sim.stats['max_stack'], 16)

    def test_stack_overflow(self):
        src = PROLOGUE + '        SSY   end\n' * 17 + 'end:    EXIT\n'
        sim = run_asm(src)
        self.assertEqual(sim.reg_read(ERROR_CODE), 1)
        self.assertEqual(sim.reg_read(STATUS), STATUS_ERROR)
        self.assertIn('SIMT stack overflow', sim.fault)

    def test_divergent_branch_overflow(self):
        # 16 entries on the stack, then a divergent branch needs a 17th.
        src = PROLOGUE + '        SSY   end\n' * 15 + '''
        ANDI  r5, r1, 1
        SSY   end                 ; 16th entry: still fine
        BZ    r5, end             ; divergent: would push a 17th entry
end:    EXIT
'''
        sim = run_asm(src)
        self.assertEqual(sim.error_code, 1)


class TestErrors(unittest.TestCase):
    def test_sync_with_empty_stack(self):
        sim = run_asm('SYNC\nEXIT')
        self.assertEqual(sim.error_code, 2)
        self.assertIn('empty SIMT stack', sim.fault)

    def test_illegal_opcodes(self):
        for op in (0x19, 0x1F, 0x2A, 0x2F, 0x35, 0x37):
            sim = run_asm(f'.word 0x{op << 26:08x}\nEXIT')
            self.assertEqual(sim.error_code, 2, hex(op))

    def test_exit_while_diverged(self):
        src = PROLOGUE + '''
        ANDI  r5, r1, 1
        SSY   j
        BZ    r5, j
        EXIT                      ; only odd lanes active here
j:      EXIT
'''
        self.assertEqual(run_asm(src).error_code, 2)

    def test_bar_while_diverged(self):
        src = PROLOGUE + '''
        ANDI  r5, r1, 1
        SSY   j
        BZ    r5, e
        BAR
        SYNC
e:      SYNC
j:      EXIT
'''
        self.assertEqual(run_asm(src).error_code, 2)

    def test_bad_launch(self):
        for wg_size, nwg in ((12, 1), (72, 1), (0, 1), (8, 0)):
            sim = run_asm('EXIT', num_wg=nwg, wg_size=wg_size)
            self.assertEqual(sim.error_code, 4, (wg_size, nwg))

    def test_misaligned(self):
        for src in ('ADDI r1, r0, 2\nLDW r2, 0(r1)\nEXIT',
                    'ADDI r1, r0, 0x100\nSTW r2, 1(r1)\nEXIT',
                    'ADDI r1, r0, 6\nLDS r2, 0(r1)\nEXIT',
                    'ADDI r1, r0, 3\nSTS r2, 0(r1)\nEXIT',
                    'ADDI r1, r0, 0x102\nATOMADD r2, r1, r1\nEXIT'):
            sim = run_asm(src)
            self.assertEqual(sim.error_code, 3, src)

    def test_misaligned_in_one_lane_only(self):
        src = PROLOGUE + '''
        ADDI  r4, r0, 0x100
        ADD   r4, r4, r3          ; 0x100 + tid * 4: aligned in every lane...
        ADDI  r7, r0, 5
        SEQ   r8, r1, r7
        ADD   r4, r4, r8          ; ...except lane 5, which is one byte off
        LDW   r9, 0(r4)
        EXIT
'''
        sim = run_asm(src)
        self.assertEqual(sim.error_code, 3)
        self.assertIn('lane 5', sim.fault)

    def test_status_and_config_registers(self):
        sim = run_asm('EXIT')
        self.assertEqual(sim.reg_read(STATUS), STATUS_DONE)
        self.assertEqual(sim.reg_read(CONFIG), 0x01080804)
        self.assertGreater(sim.cycles, 0)
        fresh = EmberSim()
        self.assertEqual(fresh.reg_read(STATUS), 0)


class TestBarrier(unittest.TestCase):
    SRC = '''
        S2R   r1, %tid
        S2R   r2, %ntid
        SHLI  r3, r1, 2
        STS   r1, 0(r3)           ; sh[tid] = tid
        BAR
        ADDI  r4, r1, 1           ; read the neighbour written by another warp
        ADDI  r5, r2, -1
        AND   r4, r4, r5          ; (tid + 1) mod ntid   (ntid is a power of two)
        SHLI  r4, r4, 2
        LDS   r6, 0(r4)
        S2R   r7, %args
        LDW   r7, 0(r7)
        ADD   r7, r7, r3
        STW   r6, 0(r7)
        EXIT
'''

    def test_barrier_orders_shared_memory(self):
        for schedule in ('rr', 'random'):
            sim = run_asm(self.SRC, wg_size=32, schedule=schedule)
            self.assertEqual(sim.error_code, 0, sim.fault)
            self.assertEqual(read_words(sim, OUT, 32), [(t + 1) % 32 for t in range(32)])
            self.assertEqual(sim.stats['barriers'], 4)       # one per warp

    def test_special_registers(self):
        src = '''
        S2R   r1, %tid
        S2R   r2, %args
        LDW   r2, 0(r2)
        SHLI  r3, r1, 5           ; 8 words per thread
        S2R   r4, %wgid
        SHLI  r5, r4, 9           ; 16 threads * 32 bytes per workgroup
        ADD   r3, r3, r5
        ADD   r2, r2, r3
        S2R   r6, %ntid
        STW   r6, 0(r2)
        S2R   r6, %wgid
        STW   r6, 4(r2)
        S2R   r6, %nwg
        STW   r6, 8(r2)
        S2R   r6, %lane
        STW   r6, 12(r2)
        S2R   r6, %warp
        STW   r6, 16(r2)
        S2R   r6, %core
        STW   r6, 20(r2)
        STW   r1, 24(r2)
        EXIT
'''
        sim = run_asm(src, num_wg=6, wg_size=16)
        self.assertEqual(sim.error_code, 0, sim.fault)
        for wg in range(6):
            for t in range(16):
                rec = read_words(sim, OUT + (wg * 16 + t) * 32, 7)
                self.assertEqual(rec, [16, wg, 6, t % 8, t // 8, wg % 4, t])


if __name__ == '__main__':
    unittest.main()
