"""Host runtime: allocator, copies, launches, error reporting."""
import unittest

import _common  # noqa: F401
import ember_sim as hw
from ember_rt import (ALIGN, Allocator, Device, EmberRuntimeError, KernelError,
                      SimBackend)


class TestAllocator(unittest.TestCase):
    def test_alignment_and_reuse(self):
        a = Allocator(0x10000, 0x10000)
        p1, p2, p3 = a.alloc(4), a.alloc(100), a.alloc(64)
        self.assertEqual([p1, p2, p3], [0x10000, 0x10040, 0x100C0])
        for p in (p1, p2, p3):
            self.assertEqual(p % ALIGN, 0)
        a.free(p2)
        self.assertEqual(a.alloc(128), p2)               # first fit reuses the hole
        a.free(p1)
        a.free(p2)
        a.free(p3)
        self.assertEqual(a.free_list, [(0x10000, 0x10000)])   # holes merged again

    def test_errors(self):
        a = Allocator(0, 256)
        a.alloc(200)
        with self.assertRaises(EmberRuntimeError):
            a.alloc(100)
        with self.assertRaises(EmberRuntimeError):
            a.free(0x1234)


class TestDevice(unittest.TestCase):
    def setUp(self):
        self.dev = Device(SimBackend())

    def test_config(self):
        d = self.dev
        self.assertEqual((d.cores, d.warp_size, d.warps_per_core, d.version), (4, 8, 8, 1))

    def test_copies(self):
        d = self.dev
        p = d.alloc_i32([1, -2, 3])
        self.assertEqual(d.read_i32(p, 3), [1, -2, 3])
        self.assertEqual(d.read_u32(p, 2), [1, 0xFFFFFFFE])
        q = d.alloc_f32([0.5, -1.25])
        self.assertEqual(d.read_f32(q, 2), [0.5, -1.25])
        self.assertEqual(d.read(q, 4), b'\x00\x00\x00\x3f')

    def test_float_and_int_arguments(self):
        # args = [out, 2.5f, 7]: out[0] = bits of 2.5f, out[1] = 7
        src = '''
        S2R  r1, %args
        LDW  r2, 0(r1)
        LDW  r3, 4(r1)
        LDW  r4, 8(r1)
        STW  r3, 0(r2)
        STW  r4, 4(r2)
        EXIT
'''
        d = self.dev
        out = d.alloc(8)
        d.run(d.load_kernel(src), 1, 8, [out, 2.5, 7])
        self.assertEqual(d.read_u32(out, 2), [0x40200000, 7])

    def test_kernel_error_is_raised_with_code(self):
        d = self.dev
        k = d.load_kernel('.word 0xFC000001\n.word 0x64000000\n')   # EXIT; illegal
        k2 = d.load_kernel('.word 0x64000000\n')
        d.run(k, 1, 8)                                   # EXIT with stray low bits: fine
        with self.assertRaises(KernelError) as cm:
            d.run(k2, 1, 8)
        self.assertEqual(cm.exception.code, 2)
        self.assertIn('illegal instruction', str(cm.exception))
        self.assertIn('illegal opcode 0x19', str(cm.exception))
        # the next launch clears the error
        d.run(k, 1, 8)
        self.assertEqual(d.be.reg_read(hw.STATUS), hw.STATUS_DONE)

    def test_launch_validation(self):
        d = self.dev
        k = d.load_kernel('EXIT')
        for bad in ((1, 12), (1, 72), (0, 8)):
            with self.assertRaises(EmberRuntimeError):
                d.launch(k, *bad)

    def test_hardware_rejects_bad_config(self):
        be = SimBackend()
        be.reg_write(hw.WG_SIZE, 20)
        be.reg_write(hw.NUM_WG, 1)
        be.reg_write(hw.CTRL, hw.CTRL_START)
        self.assertEqual(be.reg_read(hw.STATUS), hw.STATUS_ERROR)
        self.assertEqual(be.reg_read(hw.ERROR_CODE), 4)
        be.reg_write(hw.CTRL, hw.CTRL_SOFT_RESET)
        self.assertEqual(be.reg_read(hw.STATUS), 0)
        self.assertEqual(be.reg_read(hw.ERROR_CODE), 0)

    def test_registers_read_back(self):
        be = SimBackend()
        for off, val in ((hw.KERNEL_PC, 0x1000), (hw.ARGS_PTR, 0x2000), (hw.NUM_WG, 9),
                         (hw.WG_SIZE, 32)):
            be.reg_write(off, val)
            self.assertEqual(be.reg_read(off), val)
        be.reg_write(hw.CONFIG, 0)                       # read-only: ignored
        self.assertEqual(be.reg_read(hw.CONFIG), 0x01080804)


if __name__ == '__main__':
    unittest.main()
