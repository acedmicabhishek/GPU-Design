"""Constrained-random programs: legal by construction, and their per-warp commit
traces do not depend on how warps are interleaved. This is the same check the
RTL-versus-model flow of Chapter 32 performs."""
import os
import tempfile
import unittest

import _common  # noqa: F401
from ember_randprog import run_on_sim
from ember_sim import compare_traces, read_rtl_trace, write_rtl_style_trace


class TestRandomPrograms(unittest.TestCase):
    def test_programs_run_cleanly_and_traces_match(self):
        for seed in range(60):
            a = run_on_sim(seed, num_wg=2, wg_size=16)
            b = run_on_sim(seed, num_wg=2, wg_size=16, schedule='random')
            self.assertEqual(a.error_code, 0, f'seed {seed}: {a.fault}')
            self.assertIsNone(compare_traces(a.trace, b.trace), f'seed {seed}')
            self.assertEqual(a.mem, b.mem, f'seed {seed}')

    def test_programs_never_read_undefined_state(self):
        # The RTL does not clear registers or shared memory when a workgroup
        # starts (their contents are undefined), so the generator must never
        # read them before writing. Fill both with garbage: nothing may change.
        import random
        import ember_sim

        class DirtyWorkgroup(ember_sim.Workgroup):
            def __init__(self, *a):
                super().__init__(*a)
                rnd = random.Random(self.wgid)
                self.shared = [rnd.getrandbits(32) for _ in self.shared]
                for w in self.warps:
                    for lane in w.regs:
                        lane[1:] = [rnd.getrandbits(32) for _ in lane[1:]]

        for seed in range(20):
            clean = run_on_sim(seed, num_wg=6, wg_size=16)
            saved, ember_sim.Workgroup = ember_sim.Workgroup, DirtyWorkgroup
            try:
                dirty = run_on_sim(seed, num_wg=6, wg_size=16)
            finally:
                ember_sim.Workgroup = saved
            self.assertIsNone(compare_traces(clean.trace, dirty.trace), f'seed {seed}')
            self.assertEqual(clean.mem, dirty.mem, f'seed {seed}')

    def test_functional_coverage(self):
        from ember_randprog import COVER_GROUPS, coverage
        total, report = coverage(range(60))
        groups = dict(COVER_GROUPS)
        for name in ('every opcode issued', 'opcode issued with a partial mask',
                     'BZ/BNZ outcome', 'shared-memory passes per access'):
            missed = [b for b in groups[name] if not total[b]]
            self.assertEqual(missed, [], name)
        self.assertTrue(total[('stack-depth', 6)])
        # Known holes, covered by directed tests instead: stack depths near the
        # 16-entry limit, and coalesced full-warp accesses.
        self.assertFalse(total[('stack-depth', 16)])
        self.assertIn('missed', report)

    def test_checker_catches_a_difference(self):
        a = run_on_sim(3)
        b = run_on_sim(3)
        i = next(i for i, e in enumerate(b.trace) if e.values is not None and i > 40)
        e = b.trace[i]
        bad = tuple(None if v is None else v ^ 1 for v in e.values)   # flip one bit per lane
        b.trace[i] = e._replace(values=bad)
        msg = compare_traces(a.trace, b.trace)
        self.assertIsNotNone(msg)
        self.assertIn(f'pc={e.pc:08x}', msg)

    def test_rtl_trace_reassembly(self):
        # Write the model's trace in the RTL tracer's format, with register
        # writes arriving late and out of program order, rebuild program order,
        # and compare: the path RTL traces take in Chapter 32.
        from ember_randprog import make_case
        sim = run_on_sim(11, num_wg=6, wg_size=16)
        words = make_case(11, num_wg=6, wg_size=16).words
        with tempfile.TemporaryDirectory() as d:
            paths = [os.path.join(d, f'commit_core{c}.trace') for c in range(4)]
            write_rtl_style_trace(sim.trace, paths)
            with open(paths[0]) as fh:
                text = fh.read()
            rtl = read_rtl_trace(paths, words)
            ends = [os.path.getsize(p) for p in paths]
            self.assertEqual(read_rtl_trace(paths, words, offsets=ends), [])   # nothing after the ends
            # a write that matches no issued instruction is reported
            with open(paths[1], 'a') as fh:
                fh.write('W 999999 1 0 7 ff' + ' 00000000' * 8 + '\n')
            with self.assertRaises(ValueError):
                read_rtl_trace(paths, words)
        self.assertIn('\nW ', text)
        self.assertEqual(len(rtl), len(sim.trace))
        self.assertIsNotNone(compare_traces(sim.trace, rtl))       # stores differ
        self.assertIsNone(compare_traces(sim.trace, rtl, check_stores=False))
        i = next(i for i, e in enumerate(rtl) if e.values is not None and i > 100)
        e = rtl[i]
        rtl[i] = e._replace(values=tuple(None if v is None else v ^ 4 for v in e.values))
        msg = compare_traces(sim.trace, rtl, check_stores=False)
        self.assertIn(f'pc={e.pc:08x}', msg)

if __name__ == '__main__':
    unittest.main()
