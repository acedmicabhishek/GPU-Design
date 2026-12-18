#!/usr/bin/env python3
"""ember_sim.py - functional reference simulator ("golden model") of the Ember v1 GPU.

It models what the hardware computes, not how fast: 4 cores, one workgroup per
core at a time, warps of 8 lanes, 32 registers per thread, the SIMT stack, the
16 KiB shared memory of each workgroup, global memory, atomics and the FP32 rules
of the spec. Each core issues one warp-instruction per tick (round-robin over
its warps), so CYCLES is an *issue-cycle estimate*: a lower bound that ignores
memory latency and pipeline stalls.

The decoder here is written independently of ember_as.py on purpose: if the
assembler and the simulator shared one opcode table, a mistake in that table
would be invisible to tests that compare them.

The host talks to it through the same interface as the hardware:
    reg_write(offset, value) / reg_read(offset)    AXI4-Lite control registers
    mem_write(addr, bytes)   / mem_read(addr, n)   global memory (DRAM)

Standard library only.
"""

import math
import random
import struct
from collections import Counter, namedtuple
from fractions import Fraction

MASK32 = 0xFFFFFFFF

# ---- v1 parameters ---------------------------------------------------------
NUM_CORES = 4
WARP_SIZE = 8
WARPS_PER_CORE = 8
NUM_REGS = 32
STACK_DEPTH = 16
SHARED_BYTES = 16 * 1024
LINE_BYTES = 64
SHARED_BANKS = 8
VERSION = 1
FULL_MASK = (1 << WARP_SIZE) - 1

# ---- control registers (byte offsets) ---------------------------------------
CTRL, STATUS, KERNEL_PC, ARGS_PTR = 0x00, 0x04, 0x08, 0x0C
NUM_WG, WG_SIZE, CYCLES, ERROR_CODE, CONFIG = 0x10, 0x14, 0x18, 0x1C, 0x20
CTRL_START, CTRL_SOFT_RESET = 0x1, 0x2
STATUS_BUSY, STATUS_DONE, STATUS_ERROR = 0x1, 0x2, 0x4

# ---- error codes -------------------------------------------------------------
ERR_NONE, ERR_STACK_OVERFLOW, ERR_ILLEGAL, ERR_MISALIGNED, ERR_BAD_LAUNCH = 0, 1, 2, 3, 4
ERROR_NAMES = {0: 'none', 1: 'SIMT stack overflow', 2: 'illegal instruction',
               3: 'misaligned access', 4: 'bad launch configuration'}

# ---- opcodes (independent copy of the spec table) ----------------------------
OPCODES = {
    0x00: 'NOP', 0x01: 'ADD', 0x02: 'SUB', 0x03: 'MUL', 0x04: 'AND', 0x05: 'OR',
    0x06: 'XOR', 0x07: 'SHL', 0x08: 'SHR', 0x09: 'SRA', 0x0A: 'SLT', 0x0B: 'SLTU',
    0x0C: 'MIN', 0x0D: 'MAX', 0x0E: 'MAD', 0x0F: 'SEQ',
    0x10: 'ADDI', 0x11: 'ANDI', 0x12: 'ORI', 0x13: 'XORI', 0x14: 'SHLI', 0x15: 'SHRI',
    0x16: 'SRAI', 0x17: 'SLTI', 0x18: 'LUI',
    0x20: 'FADD', 0x21: 'FSUB', 0x22: 'FMUL', 0x23: 'FFMA', 0x24: 'FMIN', 0x25: 'FMAX',
    0x26: 'FSLT', 0x27: 'FSEQ', 0x28: 'I2F', 0x29: 'F2I',
    0x30: 'LDW', 0x31: 'STW', 0x32: 'LDS', 0x33: 'STS', 0x34: 'ATOMADD',
    0x38: 'JMP', 0x39: 'BZ', 0x3A: 'BNZ', 0x3B: 'SSY', 0x3C: 'SYNC', 0x3D: 'BAR',
    0x3E: 'S2R', 0x3F: 'EXIT',
}
ALU_R_OPS = {'ADD', 'SUB', 'MUL', 'AND', 'OR', 'XOR', 'SHL', 'SHR', 'SRA', 'SLT', 'SLTU',
             'MIN', 'MAX', 'SEQ'}
ALU_I_OPS = {'ADDI', 'ANDI', 'ORI', 'XORI', 'SHLI', 'SHRI', 'SRAI', 'SLTI', 'LUI'}
ZEXT_IMM_OPS = {'ANDI', 'ORI', 'XORI', 'LUI'}
FPU_OPS = {'FADD', 'FSUB', 'FMUL', 'FFMA', 'FMIN', 'FMAX', 'FSLT', 'FSEQ', 'I2F', 'F2I'}

SR_TID, SR_NTID, SR_WGID, SR_NWG, SR_LANE, SR_WARP, SR_CORE, SR_ARGS, SR_CLOCK = range(9)


def s32(x):
    """Interpret a 32-bit pattern as a signed integer."""
    x &= MASK32
    return x - (1 << 32) if x & 0x80000000 else x


def sext16(x):
    return x - 0x10000 if x & 0x8000 else x


# =============================================================================
# FP32 arithmetic with Ember's rules: round-to-nearest-even only, denormal inputs
# and outputs flushed to zero (sign kept), NaN results are 0x7FC00000.
# =============================================================================
F32_NAN = 0x7FC00000
F32_INF = 0x7F800000
_TWO_M125 = 2.0 ** -125
_TWO_127 = 2.0 ** 127


def f32_bits(x):
    """Python float -> FP32 bit pattern (plain IEEE conversion, no Ember rules)."""
    return struct.unpack('<I', struct.pack('<f', x))[0]


def bits_f32(b):
    """FP32 bit pattern -> Python float (exact)."""
    return struct.unpack('<f', struct.pack('<I', b & MASK32))[0]


def ftz(b):
    """Flush a denormal input to a zero of the same sign."""
    if (b & 0x7F800000) == 0:
        return b & 0x80000000
    return b & MASK32


def _round_exact(q, negative_zero=False):
    """Round an exact rational q to FP32 bits: RNE, overflow -> inf,
    results below the smallest normal (2^-126) flushed to zero."""
    if q == 0:
        return 0x80000000 if negative_zero else 0
    sign = 0x80000000 if q < 0 else 0
    q = abs(q)
    n, d = q.numerator, q.denominator
    e = n.bit_length() - d.bit_length()          # floor(log2 q) is e or e-1
    if (n << max(0, -e)) < (d << max(0, e)):
        e -= 1                                   # now 2^e <= q < 2^(e+1)
    shift = 23 - e                               # scale to a 24-bit significand
    num, den = (n << shift, d) if shift >= 0 else (n, d << -shift)
    m, rem = divmod(num, den)
    if 2 * rem > den or (2 * rem == den and (m & 1)):
        m += 1                                   # round to nearest, ties to even
    if m == 1 << 24:
        m >>= 1
        e += 1
    if e > 127:
        return sign | F32_INF
    if e < -126:
        return sign                              # flush-to-zero
    return sign | ((e + 127) << 23) | (m & 0x7FFFFF)


def f32_from_double(x):
    """Round a double that is the exact (or innocuously double-rounded) result
    of an FP32 add/sub/mul to Ember FP32 bits."""
    if x != x:
        return F32_NAN
    if math.isinf(x):
        return F32_INF | (0x80000000 if x < 0 else 0)
    if x == 0.0:
        return 0x80000000 if math.copysign(1.0, x) < 0 else 0
    if _TWO_M125 <= abs(x) < _TWO_127:           # comfortably normal: C cast is RNE
        return f32_bits(x)
    return _round_exact(Fraction(x))             # near underflow/overflow: exact path


def fp_add(a, b):
    return f32_from_double(bits_f32(ftz(a)) + bits_f32(ftz(b)))


def fp_sub(a, b):
    return f32_from_double(bits_f32(ftz(a)) - bits_f32(ftz(b)))


def fp_mul(a, b):
    return f32_from_double(bits_f32(ftz(a)) * bits_f32(ftz(b)))


def fp_fma(a, b, c):
    """a*b + c with a single rounding (exact rational arithmetic)."""
    fa, fb, fc = bits_f32(ftz(a)), bits_f32(ftz(b)), bits_f32(ftz(c))
    if not (math.isfinite(fa) and math.isfinite(fb) and math.isfinite(fc)):
        return f32_from_double(fa * fb + fc)     # inf/NaN cases
    q = Fraction(fa) * Fraction(fb) + Fraction(fc)
    if q == 0:                                   # sign of an exact zero, IEEE rules
        return f32_from_double(fa * fb + fc)
    return _round_exact(q)


def _fp_select(a, b, want_min):
    a, b = ftz(a), ftz(b)
    fa, fb = bits_f32(a), bits_f32(b)
    if fa != fa and fb != fb:
        return F32_NAN
    if fa != fa:
        return b
    if fb != fb:
        return a
    if fa == fb:                                 # equal, or +0 vs -0: -0 is smaller
        neg = a if a & 0x80000000 else b
        pos = b if neg is a else a
        return neg if want_min else pos
    return a if (fa < fb) == want_min else b


def fp_min(a, b):
    return _fp_select(a, b, True)


def fp_max(a, b):
    return _fp_select(a, b, False)


def fp_slt(a, b):
    return 1 if bits_f32(ftz(a)) < bits_f32(ftz(b)) else 0     # False if NaN


def fp_seq(a, b):
    return 1 if bits_f32(ftz(a)) == bits_f32(ftz(b)) else 0    # False if NaN


def fp_i2f(a):
    return f32_bits(float(s32(a)))     # int32 is exact in a double; one RNE rounding


def fp_f2i(a):
    f = bits_f32(ftz(a))
    if f != f:
        return 0
    if f >= 2147483648.0:
        return 0x7FFFFFFF
    if f < -2147483648.0:
        return 0x80000000
    return int(f) & MASK32             # int() truncates toward zero


# =============================================================================
# The integer ALU as a pure function, with the same interface as the RTL module
# ember_alu: op, a = rs1, b = rs2, c = rs3, imm = already-extended immediate.
# (For LUI the immediate is the zero-extended imm16 and the ALU shifts it.)
# =============================================================================
def alu(op, a, b, c, imm):
    """Reference integer ALU. `op` is a mnemonic or an opcode number."""
    if isinstance(op, int):
        op = OPCODES[op]
    a, b, c, imm = a & MASK32, b & MASK32, c & MASK32, imm & MASK32
    if op in ALU_I_OPS:
        b = imm
    if op in ('ADD', 'ADDI'):
        return (a + b) & MASK32
    if op == 'SUB':
        return (a - b) & MASK32
    if op == 'MUL':
        return (a * b) & MASK32
    if op == 'MAD':
        return (a * b + c) & MASK32
    if op in ('AND', 'ANDI'):
        return a & b
    if op in ('OR', 'ORI'):
        return a | b
    if op in ('XOR', 'XORI'):
        return a ^ b
    if op in ('SHL', 'SHLI'):
        return (a << (b & 31)) & MASK32
    if op in ('SHR', 'SHRI'):
        return a >> (b & 31)
    if op in ('SRA', 'SRAI'):
        return (s32(a) >> (b & 31)) & MASK32
    if op in ('SLT', 'SLTI'):
        return 1 if s32(a) < s32(b) else 0
    if op == 'SLTU':
        return 1 if a < b else 0
    if op == 'MIN':
        return a if s32(a) <= s32(b) else b
    if op == 'MAX':
        return a if s32(a) >= s32(b) else b
    if op == 'SEQ':
        return 1 if a == b else 0
    if op == 'LUI':
        return (b << 16) & MASK32
    raise ValueError(f'{op} is not an ALU operation')


def extend_imm(op, imm16):
    """Immediate extension rule of the spec (what the decoder hands the ALU)."""
    return imm16 & 0xFFFF if op in ZEXT_IMM_OPS else sext16(imm16) & MASK32


def fpu(op, a, b, c=0):
    """Reference FPU (FP32 and conversions) on bit patterns."""
    if op == 'FADD':
        return fp_add(a, b)
    if op == 'FSUB':
        return fp_sub(a, b)
    if op == 'FMUL':
        return fp_mul(a, b)
    if op == 'FFMA':
        return fp_fma(a, b, c)
    if op == 'FMIN':
        return fp_min(a, b)
    if op == 'FMAX':
        return fp_max(a, b)
    if op == 'FSLT':
        return fp_slt(a, b)
    if op == 'FSEQ':
        return fp_seq(a, b)
    if op == 'I2F':
        return fp_i2f(a)
    if op == 'F2I':
        return fp_f2i(a)
    raise ValueError(f'{op} is not an FPU operation')


# =============================================================================
# Trace records: one per issued warp-instruction ("commit trace").
# =============================================================================
TraceEntry = namedtuple('TraceEntry',
                        'cycle core wg warp pc word mask rd values stores')
# values: tuple of 8 (value or None for inactive lanes) if the instruction
#         wrote a register (rd != 0), else None
# stores: tuple of (space, addr, value) for STW/STS/ATOMADD, space 'g' or 's'


def format_entry(e, disasm=None):
    text = disasm(e.word, e.pc) if disasm else f'{e.word:08x}'
    s = f'c{e.core} wg{e.wg} w{e.warp} pc={e.pc:08x} m={e.mask:02x}  {text:<26}'
    if e.values is not None:
        s += f' r{e.rd}=[' + ' '.join('--------' if v is None else f'{v:08x}'
                                      for v in e.values) + ']'
    for space, addr, val in e.stores:
        s += f' {space}[{addr:08x}]={val:08x}'
    return s


def commit_key(e, check_stores=True):
    """The part of a trace entry that must match between two implementations
    (timing, core number and interleaving are allowed to differ)."""
    return (e.pc, e.word, e.mask, e.rd, e.values, e.stores if check_stores else ())


def compare_traces(expected, actual, check_stores=True):
    """Compare two commit traces warp by warp. Returns None if they match, or a
    string describing the first mismatch. Pass check_stores=False when one side
    (the RTL tracer of Chapter 32) does not record store data; compare final
    memory contents instead."""
    def split(trace):
        streams = {}
        for e in trace:
            streams.setdefault((e.wg, e.warp), []).append(e)
        return streams
    exp, act = split(expected), split(actual)
    for key in sorted(set(exp) | set(act)):
        es, as_ = exp.get(key, []), act.get(key, [])
        for i, (x, y) in enumerate(zip(es, as_)):
            if commit_key(x, check_stores) != commit_key(y, check_stores):
                return (f'wg{key[0]} warp{key[1]} instruction #{i}:\n'
                        f'  expected {format_entry(x)}\n  actual   {format_entry(y)}')
        if len(es) != len(as_):
            return (f'wg{key[0]} warp{key[1]}: expected {len(es)} instructions, '
                    f'got {len(as_)}')
    return None


def read_rtl_trace(paths, words, code_addr=0x1000, offsets=None):
    """Rebuild program-order commit traces from the files written by the RTL's
    simulation-only tracer (Chapter 32), one file per core. Two kinds of line,
    pc, mask and lane values in hex, everything else decimal:
        I cycle wg warp pc mask we rd           a warp-instruction issued
        W cycle wg warp rd mask v0 v1 ... v7    a register-file write
    `words` and `code_addr` give the program, so that entries carry the
    instruction word like the model's. Writes can arrive out of program order,
    because a warp keeps issuing while an older load is in flight. Each write is
    matched with the oldest unfinished instruction of its warp that writes the
    same register (the scoreboard allows only one), and an instruction is
    emitted once it and all older instructions of its warp are complete: the
    retirement rule of a reorder buffer. offsets, if given, are byte positions
    to start each file from (to read only what the latest kernel wrote)."""
    code = {code_addr + 4 * i: w for i, w in enumerate(words)}
    out = []
    for core, path in enumerate(paths):
        queues = {}                       # (wg, warp) -> [[entry, complete], ...]
        with open(path) as fh:
            if offsets:
                fh.seek(offsets[core])
            for n, line in enumerate(fh, 1):
                f = line.split()
                if not f:
                    continue
                try:
                    kind = f[0]
                    cycle, wg, warp = int(f[1]), int(f[2]), int(f[3])
                    if kind == 'I':
                        pc, mask, we, rd = int(f[4], 16), int(f[5], 16), int(f[6]), int(f[7])
                    elif kind == 'W':
                        rd, mask = int(f[4]), int(f[5], 16)
                        lanes = [int(x, 16) for x in f[6:6 + WARP_SIZE]]
                        if len(lanes) != WARP_SIZE:
                            raise ValueError
                    else:
                        raise ValueError
                except (ValueError, IndexError):
                    raise ValueError(f'{path}:{n}: cannot parse {line.strip()!r} '
                                     f'(X or Z values in the RTL?)') from None
                q = queues.setdefault((wg, warp), [])
                if kind == 'I':
                    writes = bool(we) and rd != 0
                    e = TraceEntry(cycle, core, wg, warp, pc, code.get(pc, 0), mask,
                                   rd if writes else 0, None, ())
                    q.append([e, not writes])
                else:
                    slot = next((s for s in q if not s[1] and s[0].rd == rd), None)
                    if slot is None:
                        raise ValueError(f'{path}:{n}: write to r{rd} by wg{wg} warp{warp} '
                                         f'matches no issued instruction')
                    slot[0] = slot[0]._replace(values=tuple(
                        v if (mask >> l) & 1 else None for l, v in enumerate(lanes)))
                    slot[1] = True
                while q and q[0][1]:
                    out.append(q.pop(0)[0])
        for (wg, warp), q in queues.items():
            if q:
                raise ValueError(f'{path}: wg{wg} warp{warp} has {len(q)} instruction(s) '
                                 f'without a register write, first at pc=0x{q[0][0].pc:x}')
    return out


def write_rtl_style_trace(trace, paths, seed=1):
    """The inverse of read_rtl_trace, for testing it: write a model trace in the
    RTL tracer's format, delaying each register write by a random latency (as
    the FPU and LSU would) while keeping writes to one register in order."""
    rng = random.Random(seed)
    records = [[] for _ in paths]
    last = {}
    for e in trace:
        rec = records[e.core]
        we = int(e.values is not None)
        rec.append((e.cycle, 0, f'I {e.cycle} {e.wg} {e.warp} {e.pc:08x} {e.mask:02x} {we} {e.rd}'))
        if we:
            key = (e.wg, e.warp, e.rd)
            t = max(e.cycle + rng.choice([1, 1, 4, 4, 9, 40]), last.get(key, 0) + 1)
            last[key] = t
            lanes = ' '.join(f'{v:08x}' if v is not None else 'deadbeef' for v in e.values)
            rec.append((t, 1, f'W {t} {e.wg} {e.warp} {e.rd} {e.mask:02x} {lanes}'))
    for path, rec in zip(paths, records):
        with open(path, 'w') as fh:
            for _, _, text in sorted(rec, key=lambda r: (r[0], r[1])):
                fh.write(text + '\n')


# =============================================================================
# Simulator state
# =============================================================================
class GpuFault(Exception):
    """Raised inside the model when the hardware would set ERROR."""

    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


class SimTimeout(Exception):
    """The kernel ran longer than max_cycles (real hardware would just hang)."""


class Warp:
    __slots__ = ('slot', 'pc', 'active', 'stack', 'regs', 'done', 'at_bar')

    def __init__(self, slot, pc):
        self.slot = slot
        self.pc = pc
        self.active = FULL_MASK
        self.stack = []                 # entries: (kind, pc, mask), kind 'SYNC'/'DIV'
        self.regs = [[0] * NUM_REGS for _ in range(WARP_SIZE)]
        self.done = False
        self.at_bar = False


class Workgroup:
    def __init__(self, wgid, core, size, pc):
        self.wgid = wgid
        self.core = core
        self.size = size
        self.warps = [Warp(i, pc) for i in range(size // WARP_SIZE)]
        self.shared = [0] * (SHARED_BYTES // 4)
        self.rr = 0                     # round-robin pointer

    def finished(self):
        return all(w.done for w in self.warps)


class EmberSim:
    """Functional model of the whole Ember v1 GPU."""

    def __init__(self, num_cores=NUM_CORES, trace=False, max_cycles=20_000_000,
                 schedule='rr', seed=0, trace_print=False):
        self.num_cores = num_cores
        self.trace_enabled = trace
        self.trace_print = trace_print      # print each instruction as it issues
        self.max_cycles = max_cycles
        self.schedule = schedule            # 'rr' round-robin, or 'random' (for tests)
        self.rng = random.Random(seed)
        self.mem = {}                       # sparse global memory: word index -> u32
        self.trace = []
        self.stats = {}
        self.cover = Counter()              # functional-coverage events (Chapter 32)
        self.fault = None                   # text describing the last error
        self._reset_regs()

    # ---- control registers ----------------------------------------------------
    def _reset_regs(self):
        self.regs = {KERNEL_PC: 0, ARGS_PTR: 0, NUM_WG: 0, WG_SIZE: 0}
        self.status = 0
        self.error_code = 0
        self.cycles = 0

    def reg_read(self, offset):
        if offset == STATUS:
            return self.status
        if offset == CYCLES:
            return self.cycles & MASK32
        if offset == ERROR_CODE:
            return self.error_code
        if offset == CONFIG:
            return (VERSION << 24) | (WARPS_PER_CORE << 16) | (WARP_SIZE << 8) | self.num_cores
        if offset in self.regs:
            return self.regs[offset]
        return 0                            # CTRL and unmapped offsets read as 0

    def reg_write(self, offset, value):
        value &= MASK32
        if offset == CTRL:
            if value & CTRL_SOFT_RESET:
                self._reset_regs()
            if value & CTRL_START:
                self._launch()              # functional model: runs to completion
        elif offset in self.regs:
            self.regs[offset] = value
        # writes to read-only or unmapped registers are ignored

    # ---- global memory (host side and kernel side) -------------------------------
    def read_word(self, addr):
        return self.mem.get((addr & MASK32) >> 2, 0)

    def write_word(self, addr, value):
        self.mem[(addr & MASK32) >> 2] = value & MASK32

    def mem_write(self, addr, data):
        data = bytes(data)
        i = 0
        while i < len(data):
            a = addr + i
            if a & 3 == 0 and len(data) - i >= 4:
                self.write_word(a, int.from_bytes(data[i:i + 4], 'little'))
                i += 4
            else:                           # unaligned head/tail: read-modify-write
                w = bytearray(self.read_word(a & ~3).to_bytes(4, 'little'))
                w[a & 3] = data[i]
                self.write_word(a & ~3, int.from_bytes(w, 'little'))
                i += 1

    def mem_read(self, addr, n):
        out = bytearray()
        a = addr & ~3
        while a < addr + n:
            out += self.read_word(a).to_bytes(4, 'little')
            a += 4
        start = addr & 3
        return bytes(out[start:start + n])

    # ---- launch ------------------------------------------------------------------
    def _launch(self):
        self.status = STATUS_BUSY
        self.error_code = 0
        self.cycles = 0
        self.fault = None
        self.trace = []
        self.stats = {'warp_insts': 0, 'thread_insts': 0, 'global_requests': 0,
                      'shared_passes': 0, 'divergent_branches': 0, 'max_stack': 0,
                      'barriers': 0, 'atomics': 0}
        self.cover = Counter()
        pc, nwg, wgs = self.regs[KERNEL_PC], self.regs[NUM_WG], self.regs[WG_SIZE]
        if wgs < 8 or wgs > 64 or wgs % 8 or nwg == 0 or pc & 3:
            self._set_error(ERR_BAD_LAUNCH,
                            f'bad launch: KERNEL_PC=0x{pc:x} NUM_WG={nwg} WG_SIZE={wgs}')
            return
        try:
            self._run(pc, nwg, wgs)
        except GpuFault as f:
            self._set_error(f.code, str(f))
            return
        self.status = STATUS_DONE

    def _set_error(self, code, msg):
        self.error_code = code
        self.status = STATUS_ERROR
        self.fault = f'ERROR {code} ({ERROR_NAMES[code]}): {msg}'

    def _run(self, pc, nwg, wgs):
        cores = [None] * self.num_cores     # the workgroup each core is running
        next_wg = 0
        self.cycle = 0
        while True:
            for c in range(self.num_cores):  # dispatcher: idle cores get the next WG
                if cores[c] is None and next_wg < nwg:
                    cores[c] = Workgroup(next_wg, c, wgs, pc)
                    next_wg += 1
            if all(wg is None for wg in cores):
                break
            for c, wg in enumerate(cores):
                if wg is None:
                    continue
                warp = self._pick_warp(wg)
                if warp is None:
                    raise GpuFault(ERR_ILLEGAL, f'deadlock in wg{wg.wgid}')  # unreachable
                self._step(wg, warp)
                if wg.finished():
                    cores[c] = None
            self.cycle += 1
            self.cycles = self.cycle
            if self.cycle > self.max_cycles:
                raise SimTimeout(f'kernel did not finish in {self.max_cycles} cycles')

    def _pick_warp(self, wg):
        ready = [w for w in wg.warps if not w.done and not w.at_bar]
        if not ready:
            return None
        if self.schedule == 'random':
            return self.rng.choice(ready)
        n = len(wg.warps)
        for i in range(n):
            w = wg.warps[(wg.rr + i) % n]
            if not w.done and not w.at_bar:
                wg.rr = (w.slot + 1) % n
                return w
        return None

    # ---- one warp-instruction ----------------------------------------------------
    def _step(self, wg, w):
        pc = w.pc
        word = self.read_word(pc)
        opc = word >> 26
        op = OPCODES.get(opc)
        rd, rs1, rs2, rs3 = (word >> 21) & 31, (word >> 16) & 31, (word >> 11) & 31, (word >> 6) & 31
        imm16 = word & 0xFFFF
        mask = w.active
        lanes = [l for l in range(WARP_SIZE) if (mask >> l) & 1]
        R = w.regs
        st = self.stats
        st['warp_insts'] += 1
        st['thread_insts'] += len(lanes)
        where = f'wg{wg.wgid} warp{w.slot} pc=0x{pc:x}'
        if op is None:
            raise GpuFault(ERR_ILLEGAL, f'{where}: illegal opcode 0x{opc:02x} (word 0x{word:08x})')
        cov = self.cover
        cov[('op', op)] += 1
        if mask != FULL_MASK:
            cov[('op-partial-mask', op)] += 1

        next_pc = (pc + 4) & MASK32
        result = None                       # per-lane values to write to rd
        stores = []

        if op in ALU_R_OPS or op == 'MAD':
            result = {l: alu(op, R[l][rs1], R[l][rs2], R[l][rs3], 0) for l in lanes}
        elif op in ALU_I_OPS:
            imm = extend_imm(op, imm16)
            result = {l: alu(op, R[l][rs1], 0, 0, imm) for l in lanes}
        elif op in FPU_OPS:
            result = {l: fpu(op, R[l][rs1], R[l][rs2], R[l][rs3]) for l in lanes}
        elif op in ('LDW', 'STW', 'LDS', 'STS'):
            off = sext16(imm16)
            addrs = {l: (R[l][rs1] + off) & MASK32 for l in lanes}
            self._check_aligned(addrs, where, op)
            if op in ('LDW', 'STW'):
                nlines = len({a // LINE_BYTES for a in addrs.values()})
                st['global_requests'] += nlines
                if mask == FULL_MASK:
                    cov[('full-warp-lines', nlines)] += 1
            if op == 'LDW':
                result = {l: self.read_word(a) for l, a in addrs.items()}
            elif op == 'STW':
                for l, a in addrs.items():          # lane order: last lane wins a tie
                    self.write_word(a, R[l][rd])
                    stores.append(('g', a, R[l][rd]))
            else:
                idx = {l: (a % SHARED_BYTES) >> 2 for l, a in addrs.items()}
                passes = self._bank_passes(idx.values())
                st['shared_passes'] += passes
                cov[('bank-passes', passes)] += 1
                if op == 'LDS':
                    result = {l: wg.shared[i] for l, i in idx.items()}
                else:
                    for l, i in idx.items():
                        wg.shared[i] = R[l][rd]
                        stores.append(('s', i << 2, R[l][rd]))
        elif op == 'ATOMADD':
            addrs = {l: R[l][rs1] for l in lanes}
            self._check_aligned(addrs, where, op)
            add = {l: R[l][rs2] for l in lanes}
            result = {}
            for l in lanes:                         # one lane at a time, in lane order
                old = self.read_word(addrs[l])
                new = (old + add[l]) & MASK32
                self.write_word(addrs[l], new)
                result[l] = old
                stores.append(('g', addrs[l], new))
            st['atomics'] += len(lanes)
        elif op == 'S2R':
            if imm16 > SR_CLOCK:
                raise GpuFault(ERR_ILLEGAL, f'{where}: unknown special register {imm16}')
            result = {l: self._special(imm16, wg, w, l) for l in lanes}
        elif op == 'NOP':
            pass
        elif op == 'JMP':
            off = word & 0x3FFFFFF
            off = off - (1 << 26) if off & (1 << 25) else off
            next_pc = (pc + 4 + (off << 2)) & MASK32
        elif op in ('BZ', 'BNZ'):
            target = (pc + 4 + (sext16(imm16) << 2)) & MASK32
            want_zero = op == 'BZ'
            taken = 0
            for l in lanes:
                if (R[l][rs1] == 0) == want_zero:
                    taken |= 1 << l
            not_taken = mask & ~taken
            cov[('branch', op, 'not taken' if taken == 0 else
                 'taken' if not_taken == 0 else 'divergent')] += 1
            if not_taken == 0:
                next_pc = target                    # uniform taken
            elif taken == 0:
                pass                                # uniform not taken
            else:                                   # divergent
                self._push(w, ('DIV', next_pc, not_taken), where)
                w.active = taken
                next_pc = target
                st['divergent_branches'] += 1
        elif op == 'SSY':
            target = (pc + 4 + (sext16(imm16) << 2)) & MASK32
            self._push(w, ('SYNC', target, mask), where)
        elif op == 'SYNC':
            if not w.stack:
                raise GpuFault(ERR_ILLEGAL, f'{where}: SYNC with an empty SIMT stack')
            _, next_pc, w.active = w.stack.pop()
        elif op == 'BAR':
            if mask != FULL_MASK:
                raise GpuFault(ERR_ILLEGAL, f'{where}: BAR executed by a diverged warp '
                                            f'(active mask 0x{mask:02x})')
            w.at_bar = True
            st['barriers'] += 1
        elif op == 'EXIT':
            if mask != FULL_MASK or w.stack:
                raise GpuFault(ERR_ILLEGAL, f'{where}: EXIT executed by a diverged warp '
                                            f'(mask 0x{mask:02x}, stack depth {len(w.stack)})')
            w.done = True
        else:
            raise AssertionError(op)

        values = None
        if result is not None and rd != 0:
            for l, v in result.items():
                R[l][rd] = v & MASK32
            values = tuple(result.get(l) for l in range(WARP_SIZE))
        w.pc = next_pc

        if op in ('BAR', 'EXIT'):               # release a barrier if everyone is there
            live = [x for x in wg.warps if not x.done]
            if live and all(x.at_bar for x in live):
                for x in live:
                    x.at_bar = False

        if self.trace_enabled or self.trace_print:
            e = TraceEntry(self.cycle, wg.core, wg.wgid, w.slot, pc, word, mask,
                           rd if values is not None else 0, values, tuple(stores))
            if self.trace_enabled:
                self.trace.append(e)
            if self.trace_print:
                from ember_as import disassemble
                print(format_entry(e, disassemble))

    def _push(self, w, entry, where):
        if len(w.stack) >= STACK_DEPTH:
            raise GpuFault(ERR_STACK_OVERFLOW,
                           f'{where}: SIMT stack overflow (pushing entry {STACK_DEPTH + 1})')
        w.stack.append(entry)
        self.cover[('stack-depth', len(w.stack))] += 1
        if len(w.stack) > self.stats['max_stack']:
            self.stats['max_stack'] = len(w.stack)

    @staticmethod
    def _check_aligned(addrs, where, op):
        for l, a in addrs.items():
            if a & 3:
                raise GpuFault(ERR_MISALIGNED,
                               f'{where}: {op} lane {l} address 0x{a:08x} is not 4-byte aligned')

    @staticmethod
    def _bank_passes(word_indices):
        """Passes a shared-memory access needs: the largest number of *different*
        words that fall in one bank (same word = broadcast)."""
        banks = {}
        for i in word_indices:
            banks.setdefault(i % SHARED_BANKS, set()).add(i)
        return max(len(s) for s in banks.values()) if banks else 0

    def _special(self, sr, wg, w, lane):
        if sr == SR_TID:
            return w.slot * WARP_SIZE + lane
        if sr == SR_NTID:
            return wg.size
        if sr == SR_WGID:
            return wg.wgid
        if sr == SR_NWG:
            return self.regs[NUM_WG]
        if sr == SR_LANE:
            return lane
        if sr == SR_WARP:
            return w.slot
        if sr == SR_CORE:
            return wg.core
        if sr == SR_ARGS:
            return self.regs[ARGS_PTR]
        return self.cycle & MASK32              # SR_CLOCK

    # ---- convenience for tests and tools ----------------------------------------------
    def run_kernel(self, words, args=(), num_wg=1, wg_size=8, code_addr=0x1000,
                   args_addr=0x800):
        """Load code and a word argument block, launch, return ERROR_CODE (0 = ok)."""
        for i, w in enumerate(words):
            self.write_word(code_addr + 4 * i, w)
        for i, a in enumerate(args):
            self.write_word(args_addr + 4 * i, a)
        self.reg_write(KERNEL_PC, code_addr)
        self.reg_write(ARGS_PTR, args_addr)
        self.reg_write(NUM_WG, num_wg)
        self.reg_write(WG_SIZE, wg_size)
        self.reg_write(CTRL, CTRL_START)
        return self.reg_read(ERROR_CODE)


def main(argv=None):
    """Run an assembly file on the simulator with a trace (a quick debugging aid)."""
    import argparse
    from ember_as import assemble, disassemble
    ap = argparse.ArgumentParser(description='Run an Ember kernel on the functional simulator')
    ap.add_argument('source', help='assembly file')
    ap.add_argument('--wg', type=int, default=1, help='number of workgroups')
    ap.add_argument('--wgsize', type=int, default=8, help='threads per workgroup')
    ap.add_argument('--args', default='', help='comma-separated argument words')
    ap.add_argument('--trace', action='store_true', help='print every instruction')
    a = ap.parse_args(argv)
    prog = assemble(open(a.source).read(), a.source)
    sim = EmberSim(trace=a.trace)
    args = [int(x, 0) & MASK32 for x in a.args.split(',') if x.strip()]
    err = sim.run_kernel(prog.words, args, a.wg, a.wgsize)
    if a.trace:
        for e in sim.trace:
            print(format_entry(e, disassemble))
    print(f'status=0x{sim.reg_read(STATUS):x} error={err} cycles={sim.reg_read(CYCLES)}')
    print('stats:', sim.stats)
    if sim.fault:
        print(sim.fault)
    return 0 if err == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
