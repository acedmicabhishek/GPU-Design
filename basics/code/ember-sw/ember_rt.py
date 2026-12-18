#!/usr/bin/env python3
"""ember_rt.py - host runtime ("driver") for the Ember v1 GPU.

The runtime knows nothing about how it reaches the GPU. It talks to a *backend*
that offers four operations: read/write a 32-bit control register and read/write
bytes of device (DRAM) memory. Two backends:

    SimBackend      wraps ember_sim.EmberSim (tested)
    UartAxiBackend  a PC talking to the FPGA over a UART-to-AXI bridge
                    (SKETCH: cannot be tested without the board; see Chapter 32)

Typical use:

    dev = Device(SimBackend())
    a = dev.alloc_f32([1.0, 2.0, 3.0])
    ...
    k = dev.load_kernel(open('kernels/vadd.s').read())
    dev.run(k, num_wg=4, wg_size=64, args=[a, b, c, n])
    print(dev.read_f32(c, n))

Standard library only.
"""

import struct
import time

import ember_sim as hw              # register offsets, status bits, error names
from ember_as import assemble

MASK32 = 0xFFFFFFFF
ALIGN = 64                          # allocations start on a cache line (coalescing)


class EmberRuntimeError(Exception):
    pass


class KernelError(EmberRuntimeError):
    """The GPU stopped with STATUS.ERROR set."""

    def __init__(self, code, detail=None):
        self.code = code
        msg = f'kernel failed: ERROR_CODE={code} ({hw.ERROR_NAMES.get(code, "unknown")})'
        if detail:
            msg += f'\n  {detail}'
        super().__init__(msg)


# =============================================================================
# Backends
# =============================================================================
class Backend:
    """What the runtime needs from the transport to the GPU."""
    dram_size = 0

    def reg_read(self, offset):
        raise NotImplementedError

    def reg_write(self, offset, value):
        raise NotImplementedError

    def mem_read(self, addr, nbytes):
        raise NotImplementedError

    def mem_write(self, addr, data):
        raise NotImplementedError

    def fault_detail(self):
        return None                 # extra debugging text, if the backend has any


class SimBackend(Backend):
    """Drives the functional simulator. START runs the kernel to completion."""

    def __init__(self, sim=None, dram_size=256 * 1024 * 1024, **sim_kwargs):
        self.sim = sim or hw.EmberSim(**sim_kwargs)
        self.dram_size = dram_size

    def reg_read(self, offset):
        return self.sim.reg_read(offset)

    def reg_write(self, offset, value):
        self.sim.reg_write(offset, value)

    def mem_read(self, addr, nbytes):
        return self.sim.mem_read(addr, nbytes)

    def mem_write(self, addr, data):
        self.sim.mem_write(addr, data)

    def fault_detail(self):
        return self.sim.fault


class UartAxiBackend(Backend):
    """SKETCH - NOT TESTED (needs the FPGA board).

    A PC drives the FPGA's UART-to-AXI bridge (Chapter 32) over the board's
    USB-UART. Bridge protocol, all fields little-endian:
        write: 'W' addr[4] data[4]   -> bridge replies 'K' after an OKAY B response
                                        ('E' if the response was an error)
        read:  'R' addr[4]           -> bridge replies data[4]
    Control registers live at ctrl_base + offset; GPU address X of DRAM is
    visible to the host at dram_base + X. Set both to match your address map
    (Chapter 30). Uses termios, so it runs on Linux and macOS."""

    def __init__(self, port='/dev/ttyUSB1', baud=115200, ctrl_base=0x4000_0000,
                 dram_base=0x0000_0000, dram_size=256 * 1024 * 1024, timeout=1.0):
        import os
        import termios
        self.ctrl_base, self.dram_base, self.dram_size = ctrl_base, dram_base, dram_size
        self.timeout = timeout
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY)
        attrs = termios.tcgetattr(self.fd)
        speed = getattr(termios, f'B{baud}')
        attrs[0] = 0                                      # iflag: raw input
        attrs[1] = 0                                      # oflag: raw output
        attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL   # 8N1
        attrs[3] = 0                                      # lflag: no echo, no canon
        attrs[4] = attrs[5] = speed
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = int(timeout * 10)
        termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
        termios.tcflush(self.fd, termios.TCIOFLUSH)

    def _xfer(self, out, nreply):
        import os
        os.write(self.fd, out)
        reply = b''
        while len(reply) < nreply:
            chunk = os.read(self.fd, nreply - len(reply))
            if not chunk:
                raise EmberRuntimeError('UART bridge timed out (is the bitstream loaded?)')
            reply += chunk
        return reply

    def _write32(self, axi_addr, value):
        if self._xfer(b'W' + struct.pack('<II', axi_addr, value & MASK32), 1) != b'K':
            raise EmberRuntimeError(f'bridge NAK on write to 0x{axi_addr:08x}')

    def _read32(self, axi_addr):
        return struct.unpack('<I', self._xfer(b'R' + struct.pack('<I', axi_addr), 4))[0]

    def reg_read(self, offset):
        return self._read32(self.ctrl_base + offset)

    def reg_write(self, offset, value):
        self._write32(self.ctrl_base + offset, value)

    def mem_write(self, addr, data):
        data = bytes(data) + b'\0' * (-len(data) % 4)      # pad to whole words
        if addr & 3:
            raise EmberRuntimeError('UartAxiBackend needs 4-byte aligned transfers')
        for i in range(0, len(data), 4):
            self._write32(self.dram_base + addr + i, int.from_bytes(data[i:i + 4], 'little'))

    def mem_read(self, addr, nbytes):
        if addr & 3:
            raise EmberRuntimeError('UartAxiBackend needs 4-byte aligned transfers')
        out = bytearray()
        for i in range(0, nbytes, 4):
            out += struct.pack('<I', self._read32(self.dram_base + addr + i))
        return bytes(out[:nbytes])


# =============================================================================
# Device memory allocator: first fit over a sorted free list, 64-byte aligned
# =============================================================================
class Allocator:
    def __init__(self, base, size):
        self.free_list = [(base, size)]     # sorted (addr, size) holes
        self.used = {}                      # addr -> size

    def alloc(self, nbytes):
        need = max(ALIGN, (nbytes + ALIGN - 1) // ALIGN * ALIGN)
        for i, (addr, size) in enumerate(self.free_list):
            if size >= need:
                if size == need:
                    del self.free_list[i]
                else:
                    self.free_list[i] = (addr + need, size - need)
                self.used[addr] = need
                return addr
        raise EmberRuntimeError(f'out of device memory (asked for {nbytes} bytes)')

    def free(self, addr):
        size = self.used.pop(addr, None)
        if size is None:
            raise EmberRuntimeError(f'free of unknown pointer 0x{addr:x}')
        self.free_list.append((addr, size))
        self.free_list.sort()
        merged = []
        for a, s in self.free_list:         # merge neighbouring holes
            if merged and merged[-1][0] + merged[-1][1] == a:
                merged[-1] = (merged[-1][0], merged[-1][1] + s)
            else:
                merged.append((a, s))
        self.free_list = merged

    def bytes_free(self):
        return sum(s for _, s in self.free_list)


# =============================================================================
# The device object: what a host program uses
# =============================================================================
class Kernel:
    def __init__(self, addr, nwords, labels):
        self.addr, self.nwords, self.labels = addr, nwords, labels


class Device:
    HEAP_BASE = 0x0001_0000             # keep low memory (and address 0) unused

    def __init__(self, backend):
        self.be = backend
        cfg = backend.reg_read(hw.CONFIG)
        self.cores = cfg & 0xFF
        self.warp_size = (cfg >> 8) & 0xFF
        self.warps_per_core = (cfg >> 16) & 0xFF
        self.version = cfg >> 24
        if self.version != 1:
            raise EmberRuntimeError(f'unexpected CONFIG 0x{cfg:08x} (version {self.version})')
        self.heap = Allocator(self.HEAP_BASE, backend.dram_size - self.HEAP_BASE)
        self.args_block = self.heap.alloc(256)          # room for 64 argument words
        self.last_cycles = 0

    # ---- memory ---------------------------------------------------------------
    def alloc(self, nbytes):
        return self.heap.alloc(nbytes)

    def free(self, ptr):
        self.heap.free(ptr)

    def write(self, ptr, data):
        self.be.mem_write(ptr, data)

    def read(self, ptr, nbytes):
        return self.be.mem_read(ptr, nbytes)

    def write_u32(self, ptr, values):
        self.write(ptr, struct.pack(f'<{len(values)}I', *[v & MASK32 for v in values]))

    def read_u32(self, ptr, count):
        return list(struct.unpack(f'<{count}I', self.read(ptr, 4 * count)))

    def read_i32(self, ptr, count):
        return list(struct.unpack(f'<{count}i', self.read(ptr, 4 * count)))

    def write_f32(self, ptr, values):
        self.write(ptr, struct.pack(f'<{len(values)}f', *values))

    def read_f32(self, ptr, count):
        return list(struct.unpack(f'<{count}f', self.read(ptr, 4 * count)))

    def alloc_i32(self, values):
        p = self.alloc(4 * max(1, len(values)))
        self.write_u32(p, values)
        return p

    def alloc_f32(self, values):
        p = self.alloc(4 * max(1, len(values)))
        self.write_f32(p, values)
        return p

    # ---- kernels -----------------------------------------------------------------
    def load_kernel(self, program):
        """program: assembly text, an ember_as.Program, or a list of words."""
        if isinstance(program, str):
            program = assemble(program)
        words = program.words if hasattr(program, 'words') else list(program)
        labels = getattr(program, 'labels', {})
        addr = self.alloc(4 * len(words))
        self.write_u32(addr, words)
        return Kernel(addr, len(words), labels)

    @staticmethod
    def _arg_word(a):
        if isinstance(a, float):
            return struct.unpack('<I', struct.pack('<f', a))[0]
        if isinstance(a, int):
            return a & MASK32
        raise EmberRuntimeError(f'kernel arguments must be int, float or pointer, not {a!r}')

    def launch(self, kernel, num_wg, wg_size, args=()):
        """Write the argument block and control registers, then START."""
        if not (8 <= wg_size <= 64 and wg_size % self.warp_size == 0):
            raise EmberRuntimeError(f'wg_size must be 8..64 and a multiple of 8, got {wg_size}')
        if num_wg < 1:
            raise EmberRuntimeError('num_wg must be at least 1')
        if len(args) > 64:
            raise EmberRuntimeError('at most 64 argument words')
        st = self.be.reg_read(hw.STATUS)
        if st & hw.STATUS_BUSY:
            raise EmberRuntimeError('the GPU is still busy with the previous launch')
        if st & hw.STATUS_ERROR:                    # Chapter 27: SOFT_RESET after a failed launch
            self.be.reg_write(hw.CTRL, hw.CTRL_SOFT_RESET)
        if args:
            self.write_u32(self.args_block, [self._arg_word(a) for a in args])
        pc = kernel.addr if isinstance(kernel, Kernel) else kernel
        self.be.reg_write(hw.KERNEL_PC, pc)
        self.be.reg_write(hw.ARGS_PTR, self.args_block)
        self.be.reg_write(hw.NUM_WG, num_wg)
        self.be.reg_write(hw.WG_SIZE, wg_size)
        self.be.reg_write(hw.CTRL, hw.CTRL_START)

    def wait(self, timeout=30.0, poll=0.001):
        """Poll STATUS until DONE or ERROR. Returns CYCLES."""
        deadline = time.monotonic() + timeout
        while True:
            st = self.be.reg_read(hw.STATUS)
            if st & hw.STATUS_ERROR:
                raise KernelError(self.be.reg_read(hw.ERROR_CODE), self.be.fault_detail())
            if st & hw.STATUS_DONE:
                self.last_cycles = self.be.reg_read(hw.CYCLES)
                return self.last_cycles
            if time.monotonic() > deadline:
                raise EmberRuntimeError(f'kernel timed out (STATUS=0x{st:x})')
            time.sleep(poll)

    def run(self, kernel, num_wg, wg_size, args=(), timeout=30.0):
        self.launch(kernel, num_wg, wg_size, args)
        return self.wait(timeout)

    def reset(self):
        self.be.reg_write(hw.CTRL, hw.CTRL_SOFT_RESET)


def _demo():
    """vadd on the simulator: python3 ember_rt.py"""
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    dev = Device(SimBackend())
    n = 100
    a = dev.alloc_f32([float(i) for i in range(n)])
    b = dev.alloc_f32([0.5 * i for i in range(n)])
    c = dev.alloc(4 * n)
    k = dev.load_kernel(open(os.path.join(here, 'kernels', 'vadd.s')).read())
    cycles = dev.run(k, num_wg=(n + 31) // 32, wg_size=32, args=[a, b, c, n])
    print('C[0:8] =', dev.read_f32(c, 8))
    print('cycles =', cycles)


if __name__ == '__main__':
    _demo()
