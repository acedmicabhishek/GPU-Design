"""cocotb system tests: the whole GPU (ember_top) driven through its AXI4-Lite
control registers, with a Python DRAM model on its AXI4 memory port, checked
against ember_sim.py (Chapter 32).

NOT RUN FOR THE BOOK: it needs cocotb, cocotbext-axi, a simulator and the RTL of
Chapters 28-30. Written for cocotb 1.9.

Top-level ports, as fixed in Chapter 30:
    clk, rst_n        clock and active-low reset
    s_axil_*          AXI4-Lite slave: the control registers at offsets 0x00-0x20
    m_axi_*           AXI4 master (128-bit data): the GPU's path to DRAM
The random-program test also needs ember_commit_tracer.sv compiled in, bound to
each ember_core, writing commit_core<N>.trace in the working directory.
Use Verilator: Chapter 28's RTL uses SystemVerilog that Icarus does not support.

Run:  make TEST=top                                  (all tests)
      make TEST=top TESTCASE=random_programs EMBER_SEED=100 EMBER_COUNT=50
"""
import os
import random
import struct
import sys
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge
from cocotbext.axi import AxiBus, AxiRam

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))      # ember-sw/
from ember_as import assemble                                        # noqa: E402
from ember_randprog import make_case                                 # noqa: E402
from ember_sim import (ARGS_PTR, CONFIG, CTRL, CTRL_SOFT_RESET, CTRL_START,  # noqa: E402
                       CYCLES, ERROR_CODE, KERNEL_PC, NUM_CORES, NUM_WG, STATUS,
                       STATUS_DONE, STATUS_ERROR, WG_SIZE, EmberSim, compare_traces,
                       f32_bits, read_rtl_trace)

CLK_NS = 10                     # 100 MHz
CODE_ADDR, ARGS_ADDR = 0x1000, 0x0800
TRACE_FILES = [f'commit_core{c}.trace' for c in range(NUM_CORES)]


class AxiLiteMaster:
    """A minimal AXI4-Lite master, one transfer at a time. Inputs to the DUT
    change on the falling edge; a handshake is checked at the rising edge,
    where the DUT samples it (Figure 32.2)."""

    def __init__(self, dut, prefix='s_axil'):
        self.clk = dut.clk
        for name in ('awaddr', 'awvalid', 'awready', 'wdata', 'wstrb', 'wvalid', 'wready',
                     'bresp', 'bvalid', 'bready', 'araddr', 'arvalid', 'arready',
                     'rdata', 'rresp', 'rvalid', 'rready'):
            setattr(self, name, getattr(dut, f'{prefix}_{name}'))
        for sig in (self.awvalid, self.wvalid, self.bready, self.arvalid, self.rready):
            sig.value = 0
        for name in ('awprot', 'arprot'):              # present on ember_top; drive 0
            sig = getattr(dut, f'{prefix}_{name}', None)
            if sig is not None:
                sig.value = 0

    async def write(self, addr, data):
        await FallingEdge(self.clk)
        self.awaddr.value, self.awvalid.value = addr, 1
        self.wdata.value, self.wstrb.value, self.wvalid.value = data, 0xF, 1
        self.bready.value = 1
        aw_done = w_done = False
        while not (aw_done and w_done):            # AW and W may finish in either order
            await RisingEdge(self.clk)
            aw_done = aw_done or self.awready.value == 1
            w_done = w_done or self.wready.value == 1
            await FallingEdge(self.clk)
            if aw_done:
                self.awvalid.value = 0
            if w_done:
                self.wvalid.value = 0
        while True:                                # wait for the write response
            await RisingEdge(self.clk)
            if self.bvalid.value == 1:
                resp = int(self.bresp.value)
                break
        await FallingEdge(self.clk)
        self.bready.value = 0
        assert resp == 0, f'AXI write to 0x{addr:02x} got response {resp}'

    async def read(self, addr):
        await FallingEdge(self.clk)
        self.araddr.value, self.arvalid.value = addr, 1
        self.rready.value = 1
        while True:
            await RisingEdge(self.clk)
            if self.arready.value == 1:
                break
        await FallingEdge(self.clk)
        self.arvalid.value = 0
        while True:
            await RisingEdge(self.clk)
            if self.rvalid.value == 1:
                data, resp = int(self.rdata.value), int(self.rresp.value)
                break
        await FallingEdge(self.clk)
        self.rready.value = 0
        assert resp == 0, f'AXI read from 0x{addr:02x} got response {resp}'
        return data


async def start(dut):
    """Clock, DRAM model, host driver, reset. Returns (host, ram)."""
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units='ns').start())
    ram = AxiRam(AxiBus.from_prefix(dut, 'm_axi'), dut.clk, dut.rst_n,
                 reset_active_level=False, size=2**28)
    host = AxiLiteMaster(dut)
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 10)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 10)
    return host, ram


def put_words(ram, addr, words):
    if words:
        ram.write(addr, b''.join(struct.pack('<I', w & 0xFFFFFFFF) for w in words))


def get_words(ram, addr, n):
    return list(struct.unpack(f'<{n}I', ram.read(addr, 4 * n)))


async def launch(host, ram, words, args, num_wg, wg_size, timeout_cycles=2_000_000):
    """What ember_rt.Device.launch + wait do, over the AXI4-Lite port.
    Code and arguments go straight into the DRAM model (a backdoor), which is
    much faster than writing them through the bus."""
    put_words(ram, CODE_ADDR, words)
    put_words(ram, ARGS_ADDR, args)
    if await host.read(STATUS) & STATUS_ERROR:
        await host.write(CTRL, CTRL_SOFT_RESET)
    await host.write(KERNEL_PC, CODE_ADDR)
    await host.write(ARGS_PTR, ARGS_ADDR)
    await host.write(NUM_WG, num_wg)
    await host.write(WG_SIZE, wg_size)
    await host.write(CTRL, CTRL_START)
    for _ in range(timeout_cycles // 200):
        await ClockCycles(host.clk, 200)
        status = await host.read(STATUS)
        if status & (STATUS_DONE | STATUS_ERROR):
            return status, await host.read(ERROR_CODE), await host.read(CYCLES)
    raise TimeoutError(f'kernel still busy after {timeout_cycles} cycles')


@cocotb.test()
async def config_and_registers(dut):
    """Bring-up step 1 in simulation: CONFIG reads back, RW registers hold values."""
    host, _ = await start(dut)
    assert await host.read(CONFIG) == 0x01080804
    assert await host.read(STATUS) == 0                  # idle after reset
    for reg, value in ((KERNEL_PC, 0x12345678), (ARGS_PTR, 0x0000ABC0),
                       (NUM_WG, 7), (WG_SIZE, 64)):
        await host.write(reg, value)
        got = await host.read(reg)
        assert got == value, f'register 0x{reg:02x}: wrote 0x{value:x}, read 0x{got:x}'


@cocotb.test()
async def vadd_end_to_end(dut):
    """vadd.s on the RTL and on the model with the same inputs; C must match bit for bit."""
    host, ram = await start(dut)
    words = assemble((Path(__file__).resolve().parent.parent / 'kernels' / 'vadd.s')
                     .read_text(), 'vadd.s').words
    n = 200                                              # not a multiple of 64
    rng = random.Random(1)
    a = [f32_bits(rng.uniform(-1e3, 1e3)) for _ in range(n)]
    b = [f32_bits(rng.uniform(-1e3, 1e3)) for _ in range(n)]
    A, B, C = 0x10000, 0x20000, 0x30000
    put_words(ram, A, a)
    put_words(ram, B, b)
    put_words(ram, C, [0xDEADBEEF] * (n + 16))           # poison, to catch stray stores
    args = [A, B, C, n]
    num_wg, wg_size = (n + 63) // 64, 64

    status, err, cycles = await launch(host, ram, words, args, num_wg, wg_size)
    assert status & STATUS_DONE and err == 0, f'status 0x{status:x}, ERROR_CODE {err}'

    sim = EmberSim()
    for base, data in ((A, a), (B, b), (C, [0xDEADBEEF] * (n + 16))):
        for i, w in enumerate(data):
            sim.write_word(base + 4 * i, w)
    assert sim.run_kernel(words, args, num_wg, wg_size) == 0
    expected = [sim.read_word(C + 4 * i) for i in range(n + 16)]
    got = get_words(ram, C, n + 16)
    bad = [i for i in range(n + 16) if got[i] != expected[i]]
    assert not bad, (f'{len(bad)} words differ, first C[{bad[0]}]: '
                     f'RTL 0x{got[bad[0]]:08x}, model 0x{expected[bad[0]]:08x}')
    dut._log.info(f'vadd n={n}: {cycles} cycles on the RTL, '
                  f'{sim.cycles} issue cycles in the model')


@cocotb.test()
async def error_paths(dut):
    """A bad launch reports ERROR_CODE 4, an undefined opcode ERROR_CODE 2, and
    after each (launch() writes SOFT_RESET first) a normal kernel completes."""
    host, ram = await start(dut)
    status, err, _ = await launch(host, ram, [0xFC000000], [], 1, 12)  # WG_SIZE not a multiple of 8
    assert status & STATUS_ERROR and err == 4, f'status 0x{status:x}, ERROR_CODE {err}'
    status, err, _ = await launch(host, ram, [0x64000000], [], 1, 8)   # opcode 0x19
    assert status & STATUS_ERROR and err == 2, f'status 0x{status:x}, ERROR_CODE {err}'
    status, err, _ = await launch(host, ram, [0xFC000000], [], 1, 8)   # EXIT
    assert status & STATUS_DONE and err == 0, f'status 0x{status:x}, ERROR_CODE {err}'


@cocotb.test()
async def random_programs(dut):
    """Random legal programs: per-warp commit traces and final memory must match."""
    host, ram = await start(dut)
    first = int(os.environ.get('EMBER_SEED', '1'))
    count = int(os.environ.get('EMBER_COUNT', '20'))
    for seed in range(first, first + count):
        case = make_case(seed, num_wg=6, wg_size=16)
        for addr, word in case.memory.items():
            put_words(ram, addr, [word])
        offsets = [os.path.getsize(p) if os.path.exists(p) else 0 for p in TRACE_FILES]

        status, err, _ = await launch(host, ram, case.words, case.args,
                                      case.num_wg, case.wg_size)
        assert err == 0, f'seed {seed}: ERROR_CODE {err}'

        sim = EmberSim(trace=True)
        for addr, word in case.memory.items():
            sim.write_word(addr, word)
        sim.run_kernel(case.words, case.args, case.num_wg, case.wg_size)
        rtl = read_rtl_trace(TRACE_FILES, case.words, CODE_ADDR, offsets)
        msg = compare_traces(sim.trace, rtl, check_stores=False)
        assert msg is None, f'seed {seed}: first mismatch\n{msg}'
        for addr in sorted(case.memory):
            got, want = get_words(ram, addr, 1)[0], sim.read_word(addr)
            assert got == want, (f'seed {seed}: memory 0x{addr:08x}: '
                                 f'RTL 0x{got:08x}, model 0x{want:08x}')
        dut._log.info(f'seed {seed}: {len(rtl)} warp-instructions match')
