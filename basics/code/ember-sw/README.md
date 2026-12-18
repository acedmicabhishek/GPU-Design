# ember-sw: software for the Ember GPU

The toolchain built in [Chapter 31](../../31-software-for-our-gpu.md) and used for verification in
[Chapter 32](../../32-verification-and-fpga.md). Python 3.8 or newer, standard library only.

| File | What it is |
|---|---|
| `ember_as.py` | Two-pass assembler and disassembler for the Ember v1 ISA |
| `ember_sim.py` | Functional reference simulator ("golden model") of the whole GPU, with the control-register interface, commit traces and statistics |
| `ember_rt.py` | Host runtime: device memory allocator, copies, kernel loading, launch and wait; simulator backend and an untested UART-to-AXI hardware backend sketch |
| `emberc.py` | Compiler from Ember-C (a tiny C-like kernel language) to Ember assembly |
| `ember_randprog.py` | Constrained-random program generator and functional-coverage report for RTL-versus-model testing |
| `kernels/` | `vadd.s`, `reduce.s`, `matmul.s` (hand-written); `*.ec` Ember-C sources and their compiled `*_ec.s` |
| `tests/` | `unittest` suite (100 tests) |
| `cocotb/` | Chapter 32's cocotb tests for `ember_alu` and `ember_top`, the RTL commit tracer and a Makefile; **not run** (they need cocotb, Verilator and the RTL) |

## Quick start

```sh
cd basics/code/ember-sw

python3 ember_as.py kernels/vadd.s --list          # assemble, show address / word / source
python3 ember_as.py kernels/vadd.s -o vadd.bin     # little-endian binary
python3 ember_as.py -d vadd.bin                    # disassemble

python3 emberc.py kernels/collatz.ec               # Ember-C -> assembly on stdout
python3 emberc.py kernels/vadd.ec --tokens         # see the lexer output
python3 emberc.py kernels/vadd.ec --ast            # see the parse tree

python3 ember_sim.py kernels/vadd.s --trace        # run with a per-instruction trace
python3 ember_rt.py                                # vadd through the runtime
python3 ember_randprog.py --seed 7                 # print a random legal program
python3 ember_randprog.py --coverage 200           # functional coverage of 200 programs

python3 -m unittest discover -s tests -v           # run every test
```

## Using the runtime from Python

```python
from ember_rt import Device, SimBackend

dev = Device(SimBackend())                  # or Device(UartAxiBackend(...)) on the FPGA
n = 1000
a = dev.alloc_f32([float(i) for i in range(n)])
b = dev.alloc_f32([2.0 * i for i in range(n)])
c = dev.alloc(4 * n)
kernel = dev.load_kernel(open('kernels/vadd.s').read())
cycles = dev.run(kernel, num_wg=16, wg_size=64, args=[a, b, c, n])
print(dev.read_f32(c, 4), cycles)            # [0.0, 3.0, 6.0, 9.0] 704
```

`Device.run` writes the argument block, sets `KERNEL_PC`, `ARGS_PTR`, `NUM_WG`, `WG_SIZE`, writes
`CTRL.START`, then polls `STATUS`. A kernel fault raises `KernelError` with the `ERROR_CODE`.

## Simulator notes

- `CYCLES` from the simulator counts issue slots: each core issues one warp-instruction per tick.
  It ignores memory latency and pipeline stalls, so it is a lower bound, not a prediction.
- `sim.stats` counts warp-instructions, active-thread instructions, global requests after
  coalescing (distinct 64-byte lines per instruction), shared-memory passes (bank conflicts),
  divergent branches, maximum SIMT stack depth, barriers and atomics.
- `EmberSim(trace=True)` records one `TraceEntry` per issued instruction; `compare_traces`
  compares two traces warp by warp, ignoring timing. `read_rtl_trace` rebuilds a
  program-order trace from the RTL tracer's files (`cocotb/ember_commit_tracer.sv`).
- `sim.cover` counts functional-coverage events (opcodes, partial masks, branch outcomes,
  stack depths, bank-conflict passes, lines per full-warp access).
- Choices the spec leaves open, made here: `BAR` or `EXIT` executed by a diverged warp,
  and `S2R` with an unknown special-register number, raise ERROR 2; a misaligned `KERNEL_PC`
  or `NUM_WG = 0` is ERROR 4; a barrier releases when every warp that has not exited has
  arrived; shared-memory addresses wrap at 16 KiB; `FMIN`/`FMAX` return the non-NaN operand
  and treat -0 as smaller than +0; results that round to below 2^-126 are flushed to zero
  (rounding is done first, with an unbounded exponent).

## The hardware backend

`UartAxiBackend` is a sketch for a PC talking to the Arty A7 board through a UART-to-AXI bridge
(protocol in Chapter 32). It has not been run against hardware. Its defaults (`ctrl_base`
0x4000_0000, `dram_base` 0) match Chapter 30's address map; change them if yours differs.
