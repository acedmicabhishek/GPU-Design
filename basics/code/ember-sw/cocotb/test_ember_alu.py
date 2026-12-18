"""cocotb unit test: the RTL integer ALU (ember_alu, Chapter 28) against the
reference ALU in ember_sim.py (Chapter 32).

NOT RUN FOR THE BOOK: it needs cocotb, Verilator (Chapter 28's RTL uses
SystemVerilog that Icarus Verilog does not fully support) and the RTL.
Written for cocotb 1.9; see Chapter 32 for the cocotb 2.0 renames.

ember_alu is combinational:
    input  ember_pkg::opcode_t op;
    input  logic [31:0] a, b, c, imm;    // a = rs1, b = rs2, c = rs3
    output logic [31:0] y;               // imm already extended by the decoder
ember_sim.alu() takes the same inputs and the same conventions: for LUI the
decoder zero-extends imm16 and the ALU shifts it (Chapter 28).

Run:  make TEST=alu            (EMBER_SEED=n picks the random seed)
"""
import os
import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import Timer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))       # ember-sw/
from ember_sim import ALU_I_OPS, ALU_R_OPS, OPCODES, alu, extend_imm  # noqa: E402

OPCODE = {name: code for code, name in OPCODES.items()}
ALU_OPS = sorted(ALU_R_OPS | ALU_I_OPS | {'MAD'}, key=OPCODE.get)
CORNERS = [0x00000000, 0x00000001, 0x00000002, 0x0000001F, 0x00000020, 0x00007FFF,
           0x00008000, 0x0000FFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF]


def operand(rng):
    """Mostly random, often a corner value, sometimes a small number."""
    k = rng.random()
    if k < 0.3:
        return rng.choice(CORNERS)
    if k < 0.4:
        return rng.randint(0, 40)          # shift amounts and small integers
    return rng.getrandbits(32)


async def check(dut, name, a, b, c, imm16):
    imm = extend_imm(name, imm16)          # what the decoder hands the ALU
    dut.op.value = OPCODE[name]
    dut.a.value = a
    dut.b.value = b
    dut.c.value = c
    dut.imm.value = imm
    await Timer(1, units='ns')             # let the combinational logic settle
    got = int(dut.y.value)                 # raises if y has X or Z bits
    want = alu(name, a, b, c, imm)
    assert got == want, (f'{name} a=0x{a:08x} b=0x{b:08x} c=0x{c:08x} imm16=0x{imm16:04x}: '
                         f'RTL 0x{got:08x}, model 0x{want:08x}')


@cocotb.test()
async def alu_corner_pairs(dut):
    """Directed: every ALU operation on every pair of corner values."""
    for name in ALU_OPS:
        for a in CORNERS:
            for b in CORNERS:
                await check(dut, name, a, b, a ^ b, b & 0xFFFF)


@cocotb.test()
async def alu_random(dut):
    """Constrained-random: 5,000 operand sets per operation."""
    seed = int(os.environ.get('EMBER_SEED', '1'))
    dut._log.info(f'EMBER_SEED={seed}')
    rng = random.Random(seed)
    for name in ALU_OPS:
        for _ in range(5000):
            await check(dut, name, operand(rng), operand(rng), operand(rng),
                        rng.getrandbits(16))
