#!/usr/bin/env python3
"""ember_randprog.py - constrained-random Ember programs for verification (Chapter 32).

Each generated program is *legal by construction*:
  - only defined opcodes; registers chosen from fixed pools;
  - every SSY has its SYNCs; loops have bounded per-lane trip counts (1..4);
    nesting is limited so the SIMT stack never exceeds 16 entries;
  - every thread loads/stores/atomically adds only inside its own 64-byte slice of
    global memory and its own 16-word slice of shared memory (slices spaced 16, 17,
    18 or 20 words apart, to vary bank conflicts), so the result does not depend
    on how warps are interleaved;
  - no reads of undefined state: every register is written before it is read,
    and the prologue fills the thread's shared slice (shared memory contents
    are undefined when a workgroup starts);
  - BAR only at the top level (never inside divergent code); one EXIT at the end;
  - no %clock or %core reads (their values depend on timing and dispatch).

Because results are interleaving-independent, the per-warp commit trace from the
RTL must match ember_sim's trace exactly (ember_sim.compare_traces).

Usage:
    python3 ember_randprog.py --seed 7          # print one program
    python3 ember_randprog.py --seed 7 --run    # run it on ember_sim and print stats
    python3 ember_randprog.py --coverage 200    # functional coverage of seeds 0..199

Launch convention: args = [scratch], where scratch points to NUM_WG * WG_SIZE * 64
bytes of zeroed (or host-initialised) global memory.
"""

import random
from collections import namedtuple

DATA = list(range(1, 17))         # r1..r16: random data
COND = [17, 18, 19]               # condition temporaries, one per nesting level
LOOP = [20, 21, 22]               # loop counters, one per nesting level
GBASE, SBASE, TMP = 28, 29, 30    # my global slice, my shared slice, scratch

R_OPS = ['ADD', 'SUB', 'MUL', 'AND', 'OR', 'XOR', 'SHL', 'SHR', 'SRA', 'SLT', 'SLTU',
         'MIN', 'MAX', 'SEQ']
I_OPS = ['ADDI', 'SLTI']                       # signed immediate
U_OPS = ['ANDI', 'ORI', 'XORI']                # unsigned immediate
SH_OPS = ['SHLI', 'SHRI', 'SRAI']
F_OPS = ['FADD', 'FSUB', 'FMUL', 'FMIN', 'FMAX', 'FSLT', 'FSEQ']
SAFE_SR = ['%tid', '%ntid', '%wgid', '%nwg', '%lane', '%warp', '%args']


class Gen:
    def __init__(self, seed, length):
        self.r = random.Random(seed)
        self.budget = length
        self.lines = []
        self.nlabel = 0

    def emit(self, s):
        self.lines.append('        ' + s)
        self.budget -= 1

    def label(self, name):
        self.lines.append(f'{name}:')

    def new_label(self, stem):
        self.nlabel += 1
        return f'{stem}{self.nlabel}'

    def d(self):
        return f'r{self.r.choice(DATA)}'

    def straight(self):
        r = self.r
        k = r.random()
        if k < 0.30:
            self.emit(f'{r.choice(R_OPS)} {self.d()}, {self.d()}, {self.d()}')
        elif k < 0.40:
            self.emit(f'{r.choice(I_OPS)} {self.d()}, {self.d()}, {r.randint(-32768, 32767)}')
        elif k < 0.47:
            self.emit(f'{r.choice(U_OPS)} {self.d()}, {self.d()}, {r.randint(0, 0xFFFF)}')
        elif k < 0.54:
            self.emit(f'{r.choice(SH_OPS)} {self.d()}, {self.d()}, {r.randint(0, 31)}')
        elif k < 0.58:
            self.emit(f'MAD {self.d()}, {self.d()}, {self.d()}, {self.d()}')
        elif k < 0.61:
            self.emit(f'LUI {self.d()}, 0x{r.randint(0, 0xFFFF):x}')
        elif k < 0.70:
            self.emit(f'{r.choice(F_OPS)} {self.d()}, {self.d()}, {self.d()}')
        elif k < 0.73:
            self.emit(f'FFMA {self.d()}, {self.d()}, {self.d()}, {self.d()}')
        elif k < 0.76:
            self.emit(f'{r.choice(["I2F", "F2I"])} {self.d()}, {self.d()}')
        elif k < 0.80:
            self.emit(f'S2R {self.d()}, {r.choice(SAFE_SR)}')
        elif k < 0.86:
            op = r.choice(['LDW', 'STW'])
            self.emit(f'{op} {self.d()}, {4 * r.randint(0, 15)}(r{GBASE})')
        elif k < 0.92:
            op = r.choice(['LDS', 'STS'])
            self.emit(f'{op} {self.d()}, {4 * r.randint(0, 15)}(r{SBASE})')
        elif k < 0.95:
            self.emit(f'ADDI r{TMP}, r{GBASE}, {4 * r.randint(0, 15)}')
            self.emit(f'ATOMADD {self.d()}, r{TMP}, {self.d()}')
        elif k < 0.97:
            self.emit('NOP')
        else:                                          # jump over a poisoned instruction
            skip = self.new_label('skip')
            self.emit(f'JMP {skip}')
            self.emit(f'ADDI {self.d()}, r0, 0x7bad')
            self.label(skip)

    def block(self, depth, loops, n):
        for _ in range(n):
            if self.budget <= 0:
                return
            k = self.r.random()
            if k < 0.12 and depth < 3:
                self.if_else(depth, loops)
            elif k < 0.20 and depth < 3 and loops < 2:
                self.loop(depth, loops)
            elif k < 0.23 and depth == 0:
                self.emit('BAR')
            else:
                self.straight()

    def if_else(self, depth, loops):
        c = COND[depth]
        join, other = self.new_label('join'), self.new_label('else')
        self.emit(f'ANDI r{c}, {self.d()}, {1 << self.r.randint(0, 3)}')   # data-dependent
        self.emit(f'SSY {join}')
        self.emit(f'{self.r.choice(["BZ", "BNZ"])} r{c}, {other}')
        self.block(depth + 1, loops, self.r.randint(1, 5))
        self.emit('SYNC')
        self.label(other)
        self.block(depth + 1, loops, self.r.randint(0, 5))
        self.emit('SYNC')
        self.label(join)

    def loop(self, depth, loops):
        cnt = LOOP[loops]
        top, done = self.new_label('loop'), self.new_label('done')
        self.emit(f'ANDI r{cnt}, {self.d()}, 3')
        self.emit(f'ADDI r{cnt}, r{cnt}, 1')       # 1..4 iterations, per lane
        self.emit(f'SSY {done}')
        self.label(top)
        self.block(depth + 1, loops + 1, self.r.randint(1, 4))
        self.emit(f'ADDI r{cnt}, r{cnt}, -1')
        self.emit(f'BNZ r{cnt}, {top}')            # lanes with iterations left go round
        self.emit('SYNC')
        self.label(done)


def generate(seed, length=120):
    """Return the assembly text of one random, legal Ember program."""
    g = Gen(seed, length)
    g.lines.append(f'; random program, seed {seed}')
    # prologue: my global slice = scratch + (wgid*ntid + tid) * 64 bytes;
    # my shared slice = tid * stride words, where the stride (16, 17, 18 or 20
    # words) sets how many lanes of a warp share a bank: 8, 1, 2 or 4.
    stride = g.r.choice([16, 17, 18, 20])
    g.emit('S2R r1, %wgid')
    g.emit('S2R r2, %ntid')
    g.emit('S2R r3, %tid')
    g.emit('MAD r4, r1, r2, r3')
    g.emit(f'S2R r{TMP}, %args')
    g.emit(f'LDW r{GBASE}, 0(r{TMP})')
    g.emit('SHLI r5, r4, 6')
    g.emit(f'ADD r{GBASE}, r{GBASE}, r5')
    g.emit(f'ADDI r{TMP}, r0, {4 * stride}')
    g.emit(f'MUL r{SBASE}, r3, r{TMP}')
    for reg in DATA[5:]:                          # seed the other data registers
        g.emit(f'LDW r{reg}, {4 * (reg % 16)}(r{GBASE})')
    for k in range(16):                           # shared memory is undefined at start:
        g.emit(f'STS r{DATA[5 + k % 11]}, {4 * k}(r{SBASE})')   # fill my slice first
    g.block(0, 0, 10_000)
    for i, reg in enumerate(DATA[:16]):           # epilogue: dump state to memory
        g.emit(f'STW r{reg}, {4 * i}(r{GBASE})')
    g.emit('EXIT')
    return '\n'.join(g.lines) + '\n'


SCRATCH = 0x10000                 # where the per-thread global slices live
Case = namedtuple('Case', 'words args memory num_wg wg_size')


def make_case(seed, num_wg=2, wg_size=16, length=120):
    """Everything needed to run one random program on any implementation (the
    simulator here, the RTL in Chapter 32): code words, the argument list, and
    the initial global memory as {byte address: word}."""
    from ember_as import assemble
    words = assemble(generate(seed, length), f'<seed {seed}>').words
    rnd = random.Random(seed ^ 0x5EED)
    memory = {SCRATCH + 4 * i: rnd.getrandbits(32) for i in range(num_wg * wg_size * 16)}
    return Case(words, [SCRATCH], memory, num_wg, wg_size)


def run_on_sim(seed, num_wg=2, wg_size=16, length=120, schedule='rr', trace=True):
    """Assemble and run one random program; returns the simulator."""
    from ember_sim import EmberSim
    case = make_case(seed, num_wg, wg_size, length)
    sim = EmberSim(trace=trace, schedule=schedule, seed=seed)
    for addr, word in case.memory.items():
        sim.write_word(addr, word)
    sim.run_kernel(case.words, case.args, num_wg, wg_size)
    return sim


# Functional-coverage bins: what we want the random programs to exercise.
ALL_OPS = ['NOP', 'ADD', 'SUB', 'MUL', 'AND', 'OR', 'XOR', 'SHL', 'SHR', 'SRA', 'SLT', 'SLTU',
           'MIN', 'MAX', 'MAD', 'SEQ', 'ADDI', 'ANDI', 'ORI', 'XORI', 'SHLI', 'SHRI', 'SRAI',
           'SLTI', 'LUI', 'FADD', 'FSUB', 'FMUL', 'FFMA', 'FMIN', 'FMAX', 'FSLT', 'FSEQ',
           'I2F', 'F2I', 'LDW', 'STW', 'LDS', 'STS', 'ATOMADD', 'JMP', 'BZ', 'BNZ', 'SSY',
           'SYNC', 'BAR', 'S2R', 'EXIT']
COVER_GROUPS = [
    ('every opcode issued', [('op', o) for o in ALL_OPS]),
    ('opcode issued with a partial mask',
     [('op-partial-mask', o) for o in ALL_OPS if o not in ('BAR', 'EXIT')]),
    ('BZ/BNZ outcome', [('branch', b, k) for b in ('BZ', 'BNZ')
                        for k in ('taken', 'not taken', 'divergent')]),
    ('SIMT stack depth reached', [('stack-depth', d) for d in range(1, 17)]),
    ('shared-memory passes per access', [('bank-passes', p) for p in range(1, 9)]),
    ('cache lines per full-warp LDW/STW', [('full-warp-lines', n) for n in range(1, 9)]),
]


def coverage(seeds, num_wg=2, wg_size=16, length=120):
    """Run many random programs; return (counter of events, report text)."""
    from collections import Counter
    total = Counter()
    for seed in seeds:
        total.update(run_on_sim(seed, num_wg, wg_size, length, trace=False).cover)
    lines = []
    for name, bins in COVER_GROUPS:
        hit = [b for b in bins if total[b]]
        missed = [b[-1] for b in bins if not total[b]]
        lines.append((f'{name:36} {len(hit):3}/{len(bins):<3}' +
                      (f'  missed: {", ".join(map(str, missed))}' if missed else '')).rstrip())
    return total, '\n'.join(lines)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='Generate a random legal Ember program')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--length', type=int, default=120)
    ap.add_argument('--run', action='store_true', help='run it on ember_sim')
    ap.add_argument('--coverage', type=int, metavar='N',
                    help='run seeds 0..N-1 and print a functional-coverage report')
    a = ap.parse_args(argv)
    if a.coverage:
        print(coverage(range(a.coverage), length=a.length)[1])
    elif a.run:
        sim = run_on_sim(a.seed, length=a.length)
        print(f'error={sim.error_code} cycles={sim.cycles} stats={sim.stats}')
        if sim.fault:
            print(sim.fault)
    else:
        print(generate(a.seed, a.length), end='')


if __name__ == '__main__':
    main()
