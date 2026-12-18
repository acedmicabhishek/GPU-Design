#!/usr/bin/env python3
"""ember_as.py - two-pass assembler and disassembler for the Ember v1 ISA.

Syntax (Chapter 27 / brief section 6.5):
    label:  OP  dst, src1, src2[, src3]   ; comment
    LDW r4, 8(r2)        STW r4, 0(r2)    (data register first)
    S2R r1, %tid         special registers %tid %ntid %wgid %nwg %lane %warp %core %args %clock
    LI  rd, imm32        pseudo: LUI rd, hi16 ; ORI rd, rd, lo16   (always 2 words)
    MOV rd, rs           pseudo: ADD rd, rs, r0
    .word value          assembler directive: emit a raw 32-bit word (data, tests)

Usage:
    python3 ember_as.py kernel.s -o kernel.bin     # little-endian binary
    python3 ember_as.py kernel.s --hex             # one hex word per line
    python3 ember_as.py kernel.s --list            # listing: address, word, source
    python3 ember_as.py -d kernel.bin              # disassemble a binary

Standard library only.
"""

import re
import struct
import sys

MASK32 = 0xFFFFFFFF

# ---------------------------------------------------------------------------
# The ISA table: mnemonic -> (opcode, format, operand syntax, immediate kind)
#   format: R, R4, I, S, B, J  (bit layouts in encode_* below)
#   syntax: how operands are written in assembly
#   imm:    'sext' signed 16-bit, 'zext' unsigned 16-bit, 'shamt' 0..31, None
# ---------------------------------------------------------------------------
ISA = {
    'NOP':     (0x00, 'R',  'none',   None),
    'ADD':     (0x01, 'R',  'rrr',    None),
    'SUB':     (0x02, 'R',  'rrr',    None),
    'MUL':     (0x03, 'R',  'rrr',    None),
    'AND':     (0x04, 'R',  'rrr',    None),
    'OR':      (0x05, 'R',  'rrr',    None),
    'XOR':     (0x06, 'R',  'rrr',    None),
    'SHL':     (0x07, 'R',  'rrr',    None),
    'SHR':     (0x08, 'R',  'rrr',    None),
    'SRA':     (0x09, 'R',  'rrr',    None),
    'SLT':     (0x0A, 'R',  'rrr',    None),
    'SLTU':    (0x0B, 'R',  'rrr',    None),
    'MIN':     (0x0C, 'R',  'rrr',    None),
    'MAX':     (0x0D, 'R',  'rrr',    None),
    'MAD':     (0x0E, 'R4', 'rrrr',   None),
    'SEQ':     (0x0F, 'R',  'rrr',    None),
    'ADDI':    (0x10, 'I',  'rri',    'sext'),
    'ANDI':    (0x11, 'I',  'rri',    'zext'),
    'ORI':     (0x12, 'I',  'rri',    'zext'),
    'XORI':    (0x13, 'I',  'rri',    'zext'),
    'SHLI':    (0x14, 'I',  'rri',    'shamt'),
    'SHRI':    (0x15, 'I',  'rri',    'shamt'),
    'SRAI':    (0x16, 'I',  'rri',    'shamt'),
    'SLTI':    (0x17, 'I',  'rri',    'sext'),
    'LUI':     (0x18, 'I',  'ri',     'zext'),
    'FADD':    (0x20, 'R',  'rrr',    None),
    'FSUB':    (0x21, 'R',  'rrr',    None),
    'FMUL':    (0x22, 'R',  'rrr',    None),
    'FFMA':    (0x23, 'R4', 'rrrr',   None),
    'FMIN':    (0x24, 'R',  'rrr',    None),
    'FMAX':    (0x25, 'R',  'rrr',    None),
    'FSLT':    (0x26, 'R',  'rrr',    None),
    'FSEQ':    (0x27, 'R',  'rrr',    None),
    'I2F':     (0x28, 'R',  'rr',     None),
    'F2I':     (0x29, 'R',  'rr',     None),
    'LDW':     (0x30, 'I',  'load',   'sext'),
    'STW':     (0x31, 'S',  'store',  'sext'),
    'LDS':     (0x32, 'I',  'load',   'sext'),
    'STS':     (0x33, 'S',  'store',  'sext'),
    'ATOMADD': (0x34, 'R',  'rrr',    None),
    'JMP':     (0x38, 'J',  'jump',   None),
    'BZ':      (0x39, 'B',  'branch', None),
    'BNZ':     (0x3A, 'B',  'branch', None),
    'SSY':     (0x3B, 'B',  'ssy',    None),
    'SYNC':    (0x3C, 'R',  'none',   None),
    'BAR':     (0x3D, 'R',  'none',   None),
    'S2R':     (0x3E, 'I',  's2r',    None),
    'EXIT':    (0x3F, 'R',  'none',   None),
}
OPCODE_TO_MNEMONIC = {v[0]: k for k, v in ISA.items()}

SPECIAL_REGS = {'%tid': 0, '%ntid': 1, '%wgid': 2, '%nwg': 3, '%lane': 4,
                '%warp': 5, '%core': 6, '%args': 7, '%clock': 8}
SPECIAL_REG_NAMES = {v: k for k, v in SPECIAL_REGS.items()}

PSEUDO_SIZES = {'LI': 2, 'MOV': 1}       # words emitted by each pseudo-instruction


class AsmError(Exception):
    """One or more assembly errors. str() gives 'file:line: message' lines."""

    def __init__(self, errors):
        self.errors = errors              # list of (filename, lineno, message, source)
        super().__init__('\n'.join(
            f'{f}:{n}: error: {m}\n    {s.strip()}' for f, n, m, s in errors))


class _LineError(Exception):
    pass


# ---------------------------------------------------------------------------
# Bit-level encoders, one per format (bit ranges are inclusive)
# ---------------------------------------------------------------------------
def encode_r(op, rd=0, rs1=0, rs2=0):
    return (op << 26) | (rd << 21) | (rs1 << 16) | (rs2 << 11)


def encode_r4(op, rd, rs1, rs2, rs3):
    return (op << 26) | (rd << 21) | (rs1 << 16) | (rs2 << 11) | (rs3 << 6)


def encode_i(op, rd, rs1, imm16):
    return (op << 26) | (rd << 21) | (rs1 << 16) | (imm16 & 0xFFFF)


def encode_s(op, rs2, rs1, imm16):
    return (op << 26) | (rs2 << 21) | (rs1 << 16) | (imm16 & 0xFFFF)


def encode_b(op, rs1, imm16):
    return (op << 26) | (rs1 << 16) | (imm16 & 0xFFFF)


def encode_j(op, imm26):
    return (op << 26) | (imm26 & 0x3FFFFFF)


# ---------------------------------------------------------------------------
# Operand parsing
# ---------------------------------------------------------------------------
_LABEL_RE = re.compile(r'^\s*([A-Za-z_.][A-Za-z0-9_.]*)\s*:')
_NAME_RE = re.compile(r'^[A-Za-z_.][A-Za-z0-9_.]*$')
_MEM_RE = re.compile(r'^(.*)\(\s*([A-Za-z0-9_]+)\s*\)$')


def parse_reg(text):
    t = text.strip().lower()
    if re.fullmatch(r'r([0-9]|[12][0-9]|3[01])', t):
        return int(t[1:])
    raise _LineError(f"expected a register r0..r31, got '{text.strip()}'")


def parse_int(text):
    t = text.strip().replace('_', '')
    try:
        return int(t, 0)
    except ValueError:
        raise _LineError(f"expected an integer, got '{text.strip()}'") from None


def check_imm(value, kind, what='immediate'):
    """Range-check an immediate and return the 16-bit field value."""
    if kind == 'sext':
        if not -0x8000 <= value <= 0x7FFF:
            raise _LineError(f'{what} {value} out of range for a signed 16-bit field '
                             '(-32768..32767)')
    elif kind == 'zext':
        if not 0 <= value <= 0xFFFF:
            raise _LineError(f'{what} {value} out of range for an unsigned 16-bit field '
                             '(0..65535)')
    elif kind == 'shamt':
        if not 0 <= value <= 31:
            raise _LineError(f'shift amount {value} out of range (0..31)')
    return value & 0xFFFF


def split_operands(text):
    text = text.strip()
    return [] if not text else [p.strip() for p in text.split(',')]


def strip_comment(line):
    i = line.find(';')
    return line if i < 0 else line[:i]


# ---------------------------------------------------------------------------
# The assembler
# ---------------------------------------------------------------------------
class Program:
    """Result of assembly."""

    def __init__(self, words, labels, listing):
        self.words = words                # list of 32-bit ints
        self.labels = labels              # name -> byte address (relative to base)
        self.listing = listing            # list of (addr, [words], lineno, source)

    def to_bytes(self):
        return b''.join(struct.pack('<I', w) for w in self.words)

    def listing_text(self):
        out = []
        for addr, words, lineno, src in self.listing:
            for k, w in enumerate(words):
                text = src.rstrip() if k == 0 else ''
                out.append(f'{addr + 4 * k:06x}  {w:08x}  {text}')
        return '\n'.join(out)


def _tokenize_line(raw):
    """Return (labels, mnemonic, operand_text) for one source line."""
    line = strip_comment(raw)
    labels = []
    while True:
        m = _LABEL_RE.match(line)
        if not m:
            break
        labels.append(m.group(1))
        line = line[m.end():]
    line = line.strip()
    if not line:
        return labels, None, ''
    parts = line.split(None, 1)
    return labels, parts[0].upper(), (parts[1] if len(parts) > 1 else '')


def assemble(source, filename='<input>', base=0):
    """Assemble Ember source text. Returns a Program; raises AsmError."""
    lines = source.splitlines()
    errors = []

    # ---- pass 1: find every label's address --------------------------------
    labels = {}
    items = []                            # (addr, lineno, mnemonic, operands, raw)
    addr = base
    for lineno, raw in enumerate(lines, 1):
        try:
            lbls, mnem, ops = _tokenize_line(raw)
            for name in lbls:
                if name in labels:
                    raise _LineError(f"label '{name}' already defined")
                labels[name] = addr
            if mnem is None:
                continue
            if mnem in ISA or mnem == '.WORD':
                size = 1
            elif mnem in PSEUDO_SIZES:
                size = PSEUDO_SIZES[mnem]
            else:
                raise _LineError(f"unknown instruction '{mnem}'")
            items.append((addr, lineno, mnem, ops, raw))
            addr += 4 * size
        except _LineError as e:
            errors.append((filename, lineno, str(e), raw))
    if errors:
        raise AsmError(errors)

    # ---- pass 2: encode, now that every label is known ---------------------
    words, listing = [], []
    for addr, lineno, mnem, ops, raw in items:
        try:
            enc = _encode_line(addr, mnem, split_operands(ops), labels)
            words.extend(enc)
            listing.append((addr, enc, lineno, raw))
        except _LineError as e:
            errors.append((filename, lineno, str(e), raw))
    if errors:
        raise AsmError(errors)
    return Program(words, labels, listing)


def _expect(ops, n, mnem, form):
    if len(ops) != n:
        raise _LineError(f'{mnem} takes {n} operand(s): {mnem} {form}'.rstrip())


def _branch_offset(target, pc, bits, labels):
    if target in labels:
        dest = labels[target]
    elif _NAME_RE.match(target):
        raise _LineError(f"undefined label '{target}'")
    else:
        dest = parse_int(target)          # an absolute byte address
    if dest & 3:
        raise _LineError(f'branch target 0x{dest:x} is not 4-byte aligned')
    off = (dest - (pc + 4)) >> 2          # target = PC + 4 + (offset << 2)
    lim = 1 << (bits - 1)
    if not -lim <= off < lim:
        raise _LineError(f"target '{target}' is too far away ({off} words)")
    return off


def _parse_mem(text):
    m = _MEM_RE.match(text.strip())
    if not m:
        raise _LineError(f"expected a memory operand like 8(r2), got '{text.strip()}'")
    off_text = m.group(1).strip()
    off = parse_int(off_text) if off_text else 0
    return check_imm(off, 'sext', 'offset'), parse_reg(m.group(2))


def _encode_line(pc, mnem, ops, labels):
    # Pseudo-instructions and directives first.
    if mnem == 'LI':
        _expect(ops, 2, mnem, 'rd, imm32')
        rd, v = parse_reg(ops[0]), parse_int(ops[1])
        if not -0x80000000 <= v <= 0xFFFFFFFF:
            raise _LineError(f'LI value {v} does not fit in 32 bits')
        v &= MASK32
        return [encode_i(ISA['LUI'][0], rd, 0, v >> 16),
                encode_i(ISA['ORI'][0], rd, rd, v & 0xFFFF)]
    if mnem == 'MOV':
        _expect(ops, 2, mnem, 'rd, rs')
        return [encode_r(ISA['ADD'][0], parse_reg(ops[0]), parse_reg(ops[1]), 0)]
    if mnem == '.WORD':
        _expect(ops, 1, mnem, 'value')
        v = parse_int(ops[0])
        if not -0x80000000 <= v <= 0xFFFFFFFF:
            raise _LineError(f'.word value {v} does not fit in 32 bits')
        return [v & MASK32]

    op, fmt, syntax, immk = ISA[mnem]
    if syntax == 'none':
        _expect(ops, 0, mnem, '')
        return [encode_r(op)]
    if syntax == 'rrr':
        _expect(ops, 3, mnem, 'rd, rs1, rs2')
        return [encode_r(op, *(parse_reg(o) for o in ops))]
    if syntax == 'rr':
        _expect(ops, 2, mnem, 'rd, rs1')
        return [encode_r(op, parse_reg(ops[0]), parse_reg(ops[1]), 0)]
    if syntax == 'rrrr':
        _expect(ops, 4, mnem, 'rd, rs1, rs2, rs3')
        return [encode_r4(op, *(parse_reg(o) for o in ops))]
    if syntax == 'rri':
        _expect(ops, 3, mnem, 'rd, rs1, imm')
        imm = check_imm(parse_int(ops[2]), immk)
        return [encode_i(op, parse_reg(ops[0]), parse_reg(ops[1]), imm)]
    if syntax == 'ri':                    # LUI rd, imm16
        _expect(ops, 2, mnem, 'rd, imm16')
        return [encode_i(op, parse_reg(ops[0]), 0, check_imm(parse_int(ops[1]), 'zext'))]
    if syntax == 'load':                  # LDW rd, imm(rs1)
        _expect(ops, 2, mnem, 'rd, offset(rs1)')
        imm, rs1 = _parse_mem(ops[1])
        return [encode_i(op, parse_reg(ops[0]), rs1, imm)]
    if syntax == 'store':                 # STW rs2, imm(rs1)
        _expect(ops, 2, mnem, 'rs2, offset(rs1)')
        imm, rs1 = _parse_mem(ops[1])
        return [encode_s(op, parse_reg(ops[0]), rs1, imm)]
    if syntax == 'branch':                # BZ rs1, label
        _expect(ops, 2, mnem, 'rs1, label')
        return [encode_b(op, parse_reg(ops[0]), _branch_offset(ops[1], pc, 16, labels))]
    if syntax == 'ssy':                   # SSY label
        _expect(ops, 1, mnem, 'label')
        return [encode_b(op, 0, _branch_offset(ops[0], pc, 16, labels))]
    if syntax == 'jump':                  # JMP label
        _expect(ops, 1, mnem, 'label')
        return [encode_j(op, _branch_offset(ops[0], pc, 26, labels))]
    if syntax == 's2r':                   # S2R rd, %sr
        _expect(ops, 2, mnem, 'rd, %special')
        name = ops[1].strip().lower()
        if name in SPECIAL_REGS:
            sr = SPECIAL_REGS[name]
        else:
            raise _LineError(f"unknown special register '{ops[1].strip()}' "
                             f"(known: {' '.join(SPECIAL_REGS)})")
        return [encode_i(op, parse_reg(ops[0]), 0, sr)]
    raise AssertionError(syntax)


# ---------------------------------------------------------------------------
# Disassembler
# ---------------------------------------------------------------------------
def _sext(v, bits):
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


def disassemble(word, pc=None, labels=None):
    """Return the assembly text for one 32-bit word.

    If pc is given, branch targets are printed as absolute addresses (or as a
    label name when `labels` maps that address to a name)."""
    word &= MASK32
    op = word >> 26
    rd, rs1, rs2, rs3 = (word >> 21) & 31, (word >> 16) & 31, (word >> 11) & 31, (word >> 6) & 31
    imm = word & 0xFFFF
    mnem = OPCODE_TO_MNEMONIC.get(op)
    if mnem is None:
        return f'.word 0x{word:08x}        ; illegal opcode 0x{op:02x}'
    _, fmt, syntax, immk = ISA[mnem]
    names = {v: k for k, v in (labels or {}).items()}

    def target(off):
        if pc is None:
            return f'{"+" if off >= 0 else ""}{off}'   # word offset
        dest = (pc + 4 + (off << 2)) & MASK32
        return names.get(dest, f'0x{dest:x}')

    if syntax == 'none':
        return mnem
    if syntax == 'rrr':
        return f'{mnem} r{rd}, r{rs1}, r{rs2}'
    if syntax == 'rr':
        return f'{mnem} r{rd}, r{rs1}'
    if syntax == 'rrrr':
        return f'{mnem} r{rd}, r{rs1}, r{rs2}, r{rs3}'
    if syntax == 'rri':
        v = _sext(imm, 16) if immk == 'sext' else (imm & 31 if immk == 'shamt' else imm)
        shown = f'0x{v:x}' if immk == 'zext' else str(v)
        return f'{mnem} r{rd}, r{rs1}, {shown}'
    if syntax == 'ri':
        return f'{mnem} r{rd}, 0x{imm:x}'
    if syntax == 'load':
        return f'{mnem} r{rd}, {_sext(imm, 16)}(r{rs1})'
    if syntax == 'store':
        return f'{mnem} r{rd}, {_sext(imm, 16)}(r{rs1})'
    if syntax == 'branch':
        return f'{mnem} r{rs1}, {target(_sext(imm, 16))}'
    if syntax == 'ssy':
        return f'{mnem} {target(_sext(imm, 16))}'
    if syntax == 'jump':
        return f'{mnem} {target(_sext(word & 0x3FFFFFF, 26))}'
    if syntax == 's2r':
        return f'{mnem} r{rd}, {SPECIAL_REG_NAMES.get(imm, str(imm))}'
    raise AssertionError(syntax)


def disassemble_program(words, base=0, labels=None):
    names = {v: k for k, v in (labels or {}).items()}
    out = []
    for i, w in enumerate(words):
        a = base + 4 * i
        if a in names:
            out.append(f'{names[a]}:')
        out.append(f'  {a:06x}  {w:08x}  {disassemble(w, a, labels)}')
    return '\n'.join(out)


def words_from_bytes(data):
    if len(data) % 4:
        raise ValueError('binary length is not a multiple of 4')
    return list(struct.unpack(f'<{len(data) // 4}I', data))


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='Ember v1 assembler / disassembler')
    ap.add_argument('input', help='assembly source (.s), or a binary with -d')
    ap.add_argument('-o', '--output', help='write a little-endian binary file')
    ap.add_argument('--hex', action='store_true', help='print one hex word per line')
    ap.add_argument('--list', action='store_true', help='print an address/word/source listing')
    ap.add_argument('-d', '--disassemble', action='store_true', help='disassemble a binary file')
    a = ap.parse_args(argv)

    if a.disassemble:
        with open(a.input, 'rb') as f:
            print(disassemble_program(words_from_bytes(f.read())))
        return 0
    with open(a.input) as f:
        src = f.read()
    try:
        prog = assemble(src, a.input)
    except AsmError as e:
        print(e, file=sys.stderr)
        return 1
    if a.output:
        with open(a.output, 'wb') as f:
            f.write(prog.to_bytes())
    if a.hex:
        print('\n'.join(f'{w:08x}' for w in prog.words))
    if a.list or not (a.output or a.hex):
        print(prog.listing_text())
    return 0


if __name__ == '__main__':
    sys.exit(main())
