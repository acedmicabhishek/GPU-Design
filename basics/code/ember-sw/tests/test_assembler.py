"""Assembler encodings checked against words computed by hand from the bit layouts:

    R  : [31:26] op | [25:21] rd | [20:16] rs1 | [15:11] rs2 | [10:0] 0
    R4 : ... | [10:6] rs3 | [5:0] 0
    I  : [31:26] op | [25:21] rd | [20:16] rs1 | [15:0] imm16
    S  : [31:26] op | [25:21] rs2 (data) | [20:16] rs1 (base) | [15:0] imm16
    B  : [31:26] op | [25:21] 0 | [20:16] rs1 | [15:0] word offset
    J  : [31:26] op | [25:0] word offset
"""
import unittest

import _common  # noqa: F401  (sets sys.path)
from ember_as import ISA, AsmError, assemble, disassemble


def words(src):
    return assemble(src).words


class TestEncodings(unittest.TestCase):
    def check(self, src, expected):
        self.assertEqual([f'{w:08x}' for w in words(src)], [f'{e:08x}' for e in expected], src)

    # ---- R format ------------------------------------------------------------
    def test_r_format(self):
        # ADD: 0x01<<26 = 0x04000000, rd 3<<21 = 0x00600000, rs1 1<<16, rs2 2<<11 = 0x1000
        self.check('ADD r3, r1, r2', [0x04611000])
        # SUB r31, r30, r29: 0x08000000 | 0x03E00000 | 0x001E0000 | 0xE800
        self.check('SUB r31, r30, r29', [0x0BFEE800])
        # ATOMADD: 0x34<<26 = 0xD0000000 | 5<<21 | 6<<16 | 7<<11
        self.check('ATOMADD r5, r6, r7', [0xD0A63800])
        # I2F: 0x28<<26 = 0xA0000000 | 2<<21 | 3<<16, rs2 field 0
        self.check('I2F r2, r3', [0xA0430000])
        # FSLT: 0x26<<26 = 0x98000000 | 1<<21 | 2<<16 | 3<<11
        self.check('FSLT r1, r2, r3', [0x98221800])
        self.check('SLT r7, r4, r6', [0x28E43000])
        self.check('FADD r15, r13, r14', [0x81ED7000])

    def test_no_operand_instructions(self):
        self.check('NOP\nSYNC\nBAR\nEXIT', [0x00000000, 0xF0000000, 0xF4000000, 0xFC000000])

    # ---- R4 format -----------------------------------------------------------
    def test_r4_format(self):
        # MAD: 0x38000000 | 4<<21 = 0x00800000 | 1<<16 | 2<<11 = 0x1000 | 3<<6 = 0xC0
        self.check('MAD r4, r1, r2, r3', [0x388110C0])
        # FFMA: 0x8C000000 | 13<<21 = 0x01A00000 | 15<<16 = 0xF0000 | 16<<11 = 0x8000 | 13<<6 = 0x340
        self.check('FFMA r13, r15, r16, r13', [0x8DAF8340])

    # ---- I format ------------------------------------------------------------
    def test_i_format(self):
        self.check('ADDI r1, r2, -1', [0x4022FFFF])          # imm -1 -> 0xFFFF
        self.check('ANDI r3, r3, 0xFFFF', [0x4463FFFF])      # zero-extended range
        self.check('SHLI r11, r4, 2', [0x51640002])
        self.check('LUI r9, 0x1234', [0x61201234])           # rs1 field 0
        self.check('SLTI r2, r3, -32768', [0x5C438000])
        self.check('LDW r6, 12(r5)', [0xC0C5000C])
        self.check('LDS r14, -4(r13)', [0xC9CDFFFC])
        self.check('LDW r1, (r2)', [0xC0220000])             # empty offset means 0
        self.check('S2R r5, %args', [0xF8A00007])            # special register in imm16
        self.check('S2R r1, %wgid', [0xF8200002])
        self.check('S2R r9, %clock', [0xF9200008])

    # ---- S format ------------------------------------------------------------
    def test_s_format(self):
        # STW: 0xC4000000 | data r15 in [25:21] = 0x01E00000 | base r12 in [20:16] = 0xC0000
        self.check('STW r15, 0(r12)', [0xC5EC0000])
        # STS: 0xCC000000 | 8<<21 = 0x01000000 | 11<<16 = 0xB0000 | 64
        self.check('STS r8, 64(r11)', [0xCD0B0040])
        self.check('STW r4, -8(r2)', [0xC482FFF8])

    # ---- B and J formats -----------------------------------------------------
    def test_branch_offsets(self):
        # target = PC + 4 + (imm << 2)
        src = '''
        loop:   ADDI r1, r1, -1     ; 0x00
                BNZ  r1, loop       ; 0x04: (0x00 - 0x08) / 4 = -2 -> 0xFFFE
                JMP  loop           ; 0x08: (0x00 - 0x0C) / 4 = -3 -> 0x3FFFFFD
                SSY  end            ; 0x0C: (0x18 - 0x10) / 4 = 2
                BZ   r7, end        ; 0x10: (0x18 - 0x14) / 4 = 1
                JMP  end            ; 0x14: (0x18 - 0x18) / 4 = 0
        end:    EXIT                ; 0x18
        '''
        self.check(src, [0x4021FFFF, 0xE801FFFE, 0xE3FFFFFD, 0xEC000002,
                         0xE4070001, 0xE0000000, 0xFC000000])

    def test_vadd_reference_kernel(self):
        prog = assemble(_common.read_text('vadd.s'))
        self.assertEqual(len(prog.words), 23)
        self.assertEqual(prog.labels, {'skip': 0x54, 'done': 0x58})
        self.assertEqual(prog.words[7], 0xEC00000E)          # SSY done   at 0x1C
        self.assertEqual(prog.words[8], 0xE407000C)          # BZ r7,skip at 0x20

    # ---- pseudo-instructions and directives ----------------------------------
    def test_pseudo_instructions(self):
        # LI -> LUI rd, hi ; ORI rd, rd, lo (always two words)
        self.check('LI r7, 0x12345678', [0x60E01234, 0x48E75678])
        self.check('LI r1, -1', [0x6020FFFF, 0x4821FFFF])
        self.check('LI r2, 5', [0x60400000, 0x48420005])
        # MOV rd, rs -> ADD rd, rs, r0
        self.check('MOV r3, r9', [0x04690000])
        self.check('.word 0xDEADBEEF', [0xDEADBEEF])

    def test_labels_after_pseudo(self):
        prog = assemble('LI r1, 7\nhere: EXIT\n')
        self.assertEqual(prog.labels['here'], 8)

    def test_syntax_details(self):
        self.check('add R3, r1, r2 ; lower case and comments', [0x04611000])
        self.check('a: b: NOP', [0])
        self.check('ADDI r1, r0, 0x7fff', [0x40207FFF])
        self.check('ANDI r1, r1, 0b1010', [0x4421000A])


class TestErrors(unittest.TestCase):
    def error_of(self, src):
        with self.assertRaises(AsmError) as cm:
            assemble(src, 'k.s')
        return str(cm.exception)

    def test_unknown_mnemonic_has_line_number(self):
        msg = self.error_of('NOP\n  FOO r1, r2\n')
        self.assertIn('k.s:2:', msg)
        self.assertIn("unknown instruction 'FOO'", msg)

    def test_operand_count(self):
        self.assertIn('ADD takes 3 operand(s)', self.error_of('ADD r1, r2'))

    def test_bad_register(self):
        self.assertIn("expected a register r0..r31, got 'r32'", self.error_of('ADD r32, r1, r2'))

    def test_immediate_ranges(self):
        self.assertIn('out of range for a signed 16-bit', self.error_of('ADDI r1, r2, 40000'))
        self.assertIn('out of range for an unsigned 16-bit', self.error_of('ORI r1, r2, -1'))
        self.assertIn('shift amount 32 out of range', self.error_of('SHLI r1, r1, 32'))
        self.assertIn('offset 32768 out of range', self.error_of('LDW r1, 32768(r2)'))
        self.assertIn('does not fit in 32 bits', self.error_of('LI r1, 0x100000000'))

    def test_labels(self):
        self.assertIn("undefined label 'nowhere'", self.error_of('BZ r1, nowhere'))
        msg = self.error_of('x: NOP\nx: NOP')
        self.assertIn('k.s:2:', msg)
        self.assertIn("label 'x' already defined", msg)

    def test_special_register(self):
        self.assertIn("unknown special register '%foo'", self.error_of('S2R r1, %foo'))

    def test_memory_operand(self):
        self.assertIn('expected a memory operand', self.error_of('LDW r1, r2'))

    def test_all_errors_reported(self):
        err = None
        try:
            assemble('ADD r1, r2, r3\nBAD1\nADD r1\nBAD2 r0', 'k.s')
        except AsmError as e:
            err = e
        self.assertEqual([n for _, n, _, _ in err.errors], [2, 4])   # pass 1 errors first


class TestDisassembler(unittest.TestCase):
    def test_round_trip_every_opcode(self):
        samples = {
            'none': '{m}', 'rrr': '{m} r1, r2, r3', 'rr': '{m} r4, r5',
            'rrrr': '{m} r1, r2, r3, r4', 'ri': '{m} r6, 0xbeef', 'load': '{m} r7, -12(r8)',
            'store': '{m} r9, 16(r10)', 's2r': '{m} r11, %lane',
        }
        imm_text = {'sext': '-5', 'zext': '0x1234', 'shamt': '7'}
        for mnem, (op, fmt, syntax, immk) in ISA.items():
            if syntax == 'rri':
                text = f'{mnem} r1, r2, {imm_text[immk]}'
            elif syntax in ('branch', 'ssy', 'jump'):
                continue
            else:
                text = samples[syntax].format(m=mnem)
            w = assemble(text).words[0]
            self.assertEqual(w >> 26, op)
            self.assertEqual(disassemble(w), text, mnem)
            self.assertEqual(assemble(disassemble(w)).words[0], w)

    def test_branch_targets(self):
        prog = assemble('top: NOP\nBZ r3, top\nSSY top\nJMP top\n')
        self.assertEqual(disassemble(prog.words[1], 4, prog.labels), 'BZ r3, top')
        self.assertEqual(disassemble(prog.words[3], 12), 'JMP 0x0')
        self.assertEqual(disassemble(prog.words[2]), 'SSY -3')

    def test_illegal_word(self):
        self.assertIn('illegal opcode 0x19', disassemble(0x64000000))


if __name__ == '__main__':
    unittest.main()
