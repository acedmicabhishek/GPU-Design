# Chapter 32: Verification and FPGA Prototyping

> **Part VII: Designing Our Own GPU** · [← Previous: Software for Our GPU](31-software-for-our-gpu.md) · [Index](README.md) · [Next: Toward Silicon and Beyond →](33-toward-silicon.md)

Chapters 28 to 30 produced the RTL of Ember, and Chapter 31 produced a simulator that says what Ember should do. This chapter connects them. First we check the RTL against the simulator: unit tests for single modules, assertions inside the design, system tests that drive the whole chip through its control registers, and random programs whose instruction-by-instruction traces are compared with the model's. Then we put the design on the Arty A7-100T board, read the timing and utilization reports, and bring the chip up one step at a time, from reading the `CONFIG` register to running `vadd` on real DRAM. One limit applies throughout: the Python tools in [`code/ember-sw/`](code/ember-sw/) were run for this book and their 100 tests pass, but no HDL simulator, cocotb installation, Vivado or board was available. The cocotb tests, SystemVerilog and Tcl here were checked by careful reading, not by running them, and each listing says so.

**What you'll learn**
- Why verification takes more effort than design, and how a golden model turns "is the RTL right?" into a question a machine can answer
- How to test a module and the whole chip with cocotb, and how an AXI4-Lite handshake works at the signal level
- How assertions, constrained-random programs, commit traces and coverage work together, and how to debug from the first mismatch to the waveform
- How Ember is built for the Arty A7-100T: clocking, the DDR3 controller, a UART-to-AXI bridge, and what the timing and utilization reports tell you
- How to bring up new hardware in small steps, and how an integrated logic analyzer shows what happens inside the running FPGA

---

## 32.1 Why verification is most of the work

A bug costs more the later it is found. In a simulation of one module it costs minutes: the failing test names the inputs. On the FPGA it costs hours, because you see only what you chose to probe and every rebuild takes a while. In silicon it costs new masks and months, or a driver workaround forever. Chip teams therefore usually spend more engineering time on verification than on design; industry surveys commonly report that it takes more than half of a project's effort.

The job has two parts. **Stimulus** makes the design do things: run instructions, take branches, miss in caches, collide on banks. **Checking** decides whether what it did was right. Stimulus is the easier part: a design that runs a million random instructions without hanging has not shown that it computed anything correctly.

For checking, Ember has the reference simulator `ember_sim.py` from [Chapter 31](31-software-for-our-gpu.md), the specification of [Chapter 27](27-specifying-our-gpu.md) in executable form. It knows the right result of every instruction, including the SIMT stack, FP32 rounding and the lane order of `ATOMADD`. With it, "is the RTL correct?" becomes "does the RTL write the same values to the same registers and memory as the model, for the same program and data?", a question a computer can ask millions of times. This **golden-model checking** is how processor and GPU teams generally work, with models in C++ or SystemC rather than Python.

The model is not automatically right. When the two disagree, either can be wrong, or the spec can be ambiguous; each mismatch is settled by reading the spec. Where the spec left a choice, [Section 31.3.6](31-software-for-our-gpu.md) recorded the model's choice, and the RTL has to make the same one.

## 32.2 A verification plan for Ember

A **verification plan** lists what must be shown to work, at which level, with which stimulus and which checker. Ember's plan has four levels.

| Level | What is tested | Stimulus | Checker | Tool |
|---|---|---|---|---|
| Unit | one module: `ember_alu`, `ember_fpu`, `ember_simt_stack`, `ember_coalescer`, `ember_mem_arbiter` | directed corner cases plus random operands | reference function from `ember_sim.py`, assertions | cocotb + Verilator |
| Core | `ember_core` with a memory model | small programs | commit trace against the model | cocotb |
| Chip | `ember_top` through AXI4-Lite, DRAM model on AXI4 | kernels and random programs | commit traces, final memory, `ERROR_CODE` | cocotb |
| System | the FPGA on the board | the same kernels with real data sizes | results compared with `ember_sim` on the PC, `CYCLES` | `ember_rt.py` with `UartAxiBackend`, ILA |

Lower levels find bugs faster and explain them better: an FPU rounding bug found by a unit test comes with the exact operands, while at chip level it shows up as a wrong value thousands of cycles later. Higher levels find the bugs between modules: a stall that arrives one cycle late, two units writing back in the same cycle, an arbiter that starves a port. Both are needed.

![Figure 32.1: Ember verification environment](images/ch32-verification-env.svg)

*Figure 32.1: The chip-level verification environment. A test case (program, data and launch parameters) runs on the RTL inside a simulator and on the golden model. A cocotb driver plays the host on the AXI4-Lite port, a Python model plays DRAM on the AXI4 port, and a monitor records every register write. The scoreboard compares commit traces, final memory and the error code; assertions inside the RTL and a coverage collector run alongside. When a test fails, the waveform dump shows the cycles around the first mismatch.*

The pieces in Figure 32.1 have standard names. A **driver** turns test intentions ("write 1 to `CTRL`") into signal activity; a **monitor** turns signals back into transactions ("warp 3 wrote r9"); a **scoreboard** compares what the design did with what the model expected; **assertions** fire inside the design the moment a rule is broken; **coverage** measures which behaviours the tests exercised. In industry these are usually built with UVM, a SystemVerilog methodology and class library. We use **cocotb**, an open-source framework that drives an HDL simulator from Python, mainly because our golden model is already in Python and a test can call it directly.

## 32.3 Unit tests with cocotb: the ALU

cocotb loads into the simulator (Verilator, Icarus Verilog and several commercial simulators) and gives Python access to every signal. A test is an `async` Python function: it assigns the design's inputs, `await`s a **trigger** (a time step, a clock edge, a signal change), and reads outputs. The simulator advances only while the test waits.

The simplest unit is the integer ALU. [Chapter 28](28-compute-core-rtl.md) defines `ember_alu` as a combinational module with inputs `op` (an `ember_pkg::opcode_t`), `a`, `b`, `c` (rs1, rs2, rs3) and `imm` (already extended by the decoder), and output `y`. The function `alu(op, a, b, c, imm)` in `ember_sim.py` has the same inputs on purpose, so the RTL is checked against the very code that runs every kernel in the model. The full test is [`code/ember-sw/cocotb/test_ember_alu.py`](code/ember-sw/cocotb/test_ember_alu.py) (not run for the book):

```python
OPCODE = {name: code for code, name in OPCODES.items()}
ALU_OPS = sorted(ALU_R_OPS | ALU_I_OPS | {'MAD'}, key=OPCODE.get)
CORNERS = [0x00000000, 0x00000001, 0x00000002, 0x0000001F, 0x00000020, 0x00007FFF,
           0x00008000, 0x0000FFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF]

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
    rng = random.Random(int(os.environ.get('EMBER_SEED', '1')))
    for name in ALU_OPS:
        for _ in range(5000):
            await check(dut, name, operand(rng), operand(rng), operand(rng),
                        rng.getrandbits(16))
```

Several habits are visible here.

- **Directed corners and random values together.** The corners are where integer logic usually breaks: 0, 1, the extreme positive and negative numbers, all ones, shift amounts 31 and 32 (only 5 bits count). Every operation sees every pair. Random operands cover the space in between; `operand()` picks a corner 30% of the time and a small number 10% of the time. That is **constrained-random**: random, but steered toward interesting values.
- **A logged, settable seed** (`EMBER_SEED`), so a failure in a nightly run can be repeated exactly.
- **A message that explains the failure**: operation, operands and both results, not just "FAIL".
- **Agreed conventions.** For `LUI`, Chapter 28's decoder and the model both pass the zero-extended immediate and let the ALU shift it. Had one side shifted in the decoder, every `LUI` would mismatch although both were "right". Unit tests are where such disagreements surface.

The test runs from a Makefile that includes cocotb's own rules ([`code/ember-sw/cocotb/Makefile`](code/ember-sw/cocotb/Makefile)):

```make
SIM           ?= verilator
TOPLEVEL_LANG ?= verilog
RTL_DIR       ?= ../../ember-rtl
TEST          ?= alu

ifeq ($(TEST),alu)
    TOPLEVEL        = ember_alu
    MODULE          = test_ember_alu
    VERILOG_SOURCES = $(RTL_DIR)/ember_pkg.sv $(RTL_DIR)/ember_alu.sv
else
    # ember_top, with the commit tracer of Section 32.6 ...
endif

ifeq ($(SIM),verilator)
    EXTRA_ARGS += --assert
endif

include $(shell cocotb-config --makefiles)/Makefile.sim
```

`make TEST=alu` compiles the two files, starts the simulator and runs every `@cocotb.test()` in the module; `RTL_DIR` points at the sources of Chapters 28 to 30. The default is Verilator, because Chapter 28's RTL uses packed arrays of structs and enum-typed ports, which Icarus Verilog does not fully support. The files target cocotb 1.9; cocotb 2.0 renamed a few things (`TOPLEVEL` to `COCOTB_TOPLEVEL`, `MODULE` to `COCOTB_TEST_MODULES`, the `units` argument of `Timer` and `Clock` to `unit`). To check the tests' Python logic without a simulator, we ran them against a Python stand-in for `ember_alu`. With a bug planted in its `SRA`, the directed test stopped at once with:

```text
SRA a=0x80000000 b=0x00000000 c=0x80000000 imm16=0x0000: RTL 0x80000001, model 0x80000000
```

The FPU is tested the same way against `fpu()`, with floating-point corners: ±0, the smallest normal and largest finite numbers, denormals (which must be flushed), ±infinity, NaN, and sums that lie exactly halfway between two FP32 values (to test round-to-nearest-even). Because the FPU is pipelined, its test keeps a queue: each cycle it drives an operation and pushes the expected result, and when a result comes out four cycles later it pops and compares. This **queue-based scoreboard** is the pattern for any unit with latency.

## 32.4 Assertions inside the design

A test checks outputs. An **assertion** checks a rule inside the design, every cycle, in every test, and when it fires it points at the cycle and module where the rule broke, often long before a wrong value reaches an output.

SystemVerilog Assertions (SVA, part of IEEE 1800) describe rules over time. `@(posedge clk)` says when to sample. `disable iff (!rst_n)` switches the check off during reset. `A |-> B` means "whenever A holds, B must hold in the same cycle", `A |=> B` means "B must hold in the next cycle", and `##[1:n] B` means "B within 1 to n cycles". `$stable(x)` is true if `x` did not change since the last sample, and `$onehot0(v)` is true if at most one bit of `v` is set. Here are checks for Ember. The issue-stage names (`issue_valid`, `issue_wid`, `iss`, `warp_mask`, `sb_pending`) are those of Chapter 28's `ember_core`; the others stand for whatever your version of the module calls the same signals:

```systemverilog
`ifndef SYNTHESIS
// ---- SIMT stack of one warp ----
// The depth never exceeds the 16 entries that exist.
a_depth_max: assert property (@(posedge clk) disable iff (!rst_n)
    depth <= 5'd16);
// A push onto a full stack raises ERROR 1; it must never wrap around.
a_overflow: assert property (@(posedge clk) disable iff (!rst_n)
    (push && depth == 5'd16) |-> overflow);
// Coverage, not a check: did any test come close to the limit?
c_nearly_full: cover property (@(posedge clk) disable iff (!rst_n)
    push && depth == 5'd15);

// ---- issue stage (ember_core) ----
// Never issue with an empty active mask.
a_mask: assert property (@(posedge clk) disable iff (!rst_n)
    issue_valid |-> warp_mask[issue_wid] != '0);
// Never issue an instruction whose destination still has a write pending.
a_waw: assert property (@(posedge clk) disable iff (!rst_n)
    (issue_valid && iss.we) |-> !sb_pending[issue_wid][iss.rd]);

// ---- register-file write port ----
// The writeback reservation works: at most one unit writes in any cycle.
a_one_writer: assert property (@(posedge clk) disable iff (!rst_n)
    $onehot0({alu_wb_valid, fpu_wb_valid, lsu_wb_valid}));

// ---- ember_mem_arbiter ----
// Grant at most one port, and only a port that is asking.
a_grant: assert property (@(posedge clk) disable iff (!rst_n)
    $onehot0(grant) && ((grant & ~req) == '0));
// Bounded fairness: a waiting request on port 0 is served within 1,600 cycles.
a_fair: assert property (@(posedge clk) disable iff (!rst_n)
    (req[0] && !grant[0]) |-> ##[1:1600] grant[0]);

// ---- AXI4 master port of ember_top (the rule of Figure 32.2) ----
// Once ARVALID is raised it stays up, with a stable address, until ARREADY.
a_ar_hold: assert property (@(posedge clk) disable iff (!rst_n)
    (m_axi_arvalid && !m_axi_arready) |=> (m_axi_arvalid && $stable(m_axi_araddr)));
`endif
```

Most of these guard **safety** properties: something bad never happens. `a_fair` is a **bounded liveness** property: something good happens within a limit. True liveness ("eventually") cannot be shown by a finite simulation, but a generous bound catches starvation. The `cover property` checks nothing; it counts how often a situation occurs, for the coverage of Section 32.6.

Assertions can sit inside the modules, wrapped in `ifndef SYNTHESIS`, or in a separate checker module attached with a `bind` statement, which leaves the design files untouched. Verilator, run with `--assert`, handles a useful and growing subset of concurrent assertions, Icarus Verilog very few, commercial simulators all of them. Where a simulator rejects a property, the rule can be written as an immediate assertion in a clocked block, which every simulator accepts:

```systemverilog
always @(posedge clk)
    if (rst_n && issue_valid)
        assert (warp_mask[issue_wid] != '0)
            else $error("warp %0d issued with an empty active mask", issue_wid);
```

Assertions are also the input to **formal verification**: a tool tries to prove a property for every input sequence up to some depth, or produces the shortest counterexample. For small control blocks (the SIMT stack, the scoreboard, the arbiter) this finds corner cases no random test would hit. SymbiYosys, built on Yosys, is an open-source front end; its open-source parser accepts only part of SVA, so immediate assertions are the portable choice there.

## 32.5 Testing the whole chip through its registers

At chip level the testbench plays two roles: the host, which writes the control registers of Section 27.9 over AXI4-Lite, and DRAM, which answers the GPU's memory requests over AXI4. The tests in [`code/ember-sw/cocotb/test_ember_top.py`](code/ember-sw/cocotb/test_ember_top.py) use the ports of `ember_top` that [Chapter 30](30-assembling-the-chip.md) fixed for this purpose: `clk`, `rst_n` (active low), the AXI4-Lite slave `s_axil_*` for the registers and the 128-bit AXI4 master `m_axi_*` for DRAM.

### 32.5.1 The AXI4-Lite handshake

AXI4-Lite has five independent channels: write address (AW), write data (W), write response (B), read address (AR) and read data (R). All use the same handshake: the sender drives `VALID` with the payload, the receiver drives `READY`, and a transfer happens on a rising edge where both are 1. Two rules keep it deadlock-free: a sender must not wait for `READY` before raising `VALID`, and once `VALID` is up it stays up, with the payload unchanged, until the transfer. The receiver may raise `READY` before, with or after `VALID`.

![Figure 32.2: AXI4-Lite write then read](images/ch32-axil-waveform.svg)

*Figure 32.2: The host writes 1 to `CTRL` (START) and then reads `STATUS`. AW and W are presented together and complete on different edges; B returns the write response; AR and R form the read. The data on the R channel, 0x2, is the DONE bit.*

A minimal master needs about forty lines. It changes the DUT's inputs on the falling edge, so they are stable before the rising edge where the DUT samples them, and checks each handshake at the rising edge:

```python
class AxiLiteMaster:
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
```

The `read` method is the same pattern on AR and R, and the constructor drives `s_axil_awprot` and `s_axil_arprot` to 0. Reading `awready` right after `await RisingEdge` gives the value the DUT saw at that edge, before its flip-flops update, which is how cocotb drivers commonly sample handshakes. We checked the driver's logic against a Python stand-in for `ember_top` whose `READY` and `VALID` outputs rose at random cycles: every transfer completed correctly. That checks the Python, not any RTL.

For memory we use `AxiRam` from the `cocotbext-axi` package, an AXI4 slave model with bursts whose contents Python can read and write directly; Chapter 29's wrapper speaks plain AXI4 so that such a model can replace the DDR3 controller. The test loads code and data **through a backdoor**, writing the model's memory directly in zero simulated time. Ember invalidates all L1 caches, instruction caches included, at every launch (Section 27.5), so the kernel sees what was placed in DRAM before START.

### 32.5.2 Launching kernels from the testbench

A launch is what `Device.launch` and `Device.wait` in `ember_rt.py` do, carried out over the AXI4-Lite port:

```python
async def launch(host, ram, words, args, num_wg, wg_size, timeout_cycles=2_000_000):
    put_words(ram, CODE_ADDR, words)               # backdoor into the DRAM model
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
```

The file contains four tests, in the order a designer would want them to pass:

1. **`config_and_registers`**: `CONFIG` reads 0x01080804, `STATUS` is 0 after reset, and `KERNEL_PC`, `ARGS_PTR`, `NUM_WG` and `WG_SIZE` read back what was written.
2. **`vadd_end_to_end`**: `vadd.s` adds two arrays of 200 random FP32 values (not a multiple of 64, so the bounds check matters) on the RTL and on `ember_sim`. The output array is preceded by "poison": 0xDEADBEEF in 16 words past the end, so a stray store beyond `C[n-1]` is caught. Every word must match bit for bit.
3. **`error_paths`**: a launch with `WG_SIZE` = 12 must fail with `ERROR_CODE` 4, a kernel made of the undefined opcode 0x19 must stop with `ERROR_CODE` 2, and after `SOFT_RESET` an `EXIT`-only kernel must complete. This checks the error paths, which normal kernels never use.
4. **`random_programs`**: the subject of the next section.

The vadd test also logs the RTL's `CYCLES` next to the model's issue-cycle count. The model's number is a lower bound (one warp-instruction per core per cycle, no memory latency), so the ratio shows how much time the RTL loses to stalls; there is no exact answer to assert.

## 32.6 Random programs, commit traces and coverage

### 32.6.1 Why random programs

Directed tests check the cases their author thought of; the bugs that reach silicon are mostly in cases nobody thought of, such as a divergent branch inside a loop while another warp's load returns while the FPU writes back. Random instruction streams produce such combinations by the million. `ember_randprog.py` generates programs that are random but legal by construction:

- only defined opcodes, with registers from fixed pools (data r1 to r16, conditions r17 to r19, loop counters r20 to r22, base addresses r28 and r29);
- `if`/`else` nested up to 3 deep and loops with 1 to 4 iterations per lane, so the SIMT stack never overflows;
- each thread loads, stores and adds atomically only inside its own 64-byte slice of global memory and its own slice of shared memory, so the result does not depend on how warps are interleaved;
- no reads of undefined state: every register is written before it is read, and the prologue fills the thread's shared-memory slice, because shared memory is undefined when a workgroup starts;
- `BAR` only outside divergent code, one `EXIT` at the end, and no reads of `%clock` or `%core`, whose values depend on timing.

The last three rules matter most. The RTL and the model schedule warps differently and start workgroups with different leftover state, so a program whose result depends on either would produce false mismatches. The test suite checks both on the model: every program gives identical per-warp traces under round-robin and random warp scheduling, and identical results when registers and shared memory start full of garbage. The second test caught a real hole in an early version of the generator, which read shared memory before writing it. The model zeroes shared memory, so it could never have shown the problem alone; on the RTL it would have looked like a hardware bug.

```text
$ python3 ember_randprog.py --seed 7
; random program, seed 7
        S2R r1, %wgid
        ...
        ANDI r20, r4, 3
        ADDI r20, r20, 1
        SSY done2
loop1:
        FADD r7, r12, r4
        ADD r7, r16, r14
        ORI r12, r10, 32561
        ADDI r20, r20, -1
        BNZ r20, loop1
        SYNC
done2:
        FSUB r3, r10, r16
```

The model runs 200 such programs (6 workgroups of 16 threads, about 2,200 warp-instructions each) in under two seconds.

### 32.6.2 Commit traces from the RTL

Comparing final memory detects most bugs, but late and without a location. Comparing every register write in program order names the first instruction that went wrong. The model already produces such a **commit trace**: one entry per warp-instruction with its PC, active mask and the value written to each active lane.

The RTL produces one through a simulation-only module, [`ember_commit_tracer.sv`](code/ember-sw/cocotb/ember_commit_tracer.sv). A `bind` statement attaches one instance to every `ember_core` without editing the design, connecting it to Chapter 28's issue and write-port signals:

```systemverilog
bind ember_core ember_commit_tracer #(.CORE_ID(CORE_ID)) u_commit_tracer (
    .clk(clk), .rst_n(rst_n), .wgid(wgid_q),
    .issue_valid(issue_valid), .issue_warp(issue_wid), .issue_pc(ib_pc[issue_wid]),
    .issue_mask(warp_mask[issue_wid]), .issue_we(iss.we), .issue_rd(iss.rd),
    .wb_valid(rf_we), .wb_warp(rf_wwid), .wb_rd(rf_wreg),
    .wb_mask(rf_wmask), .wb_data(rf_wdata));
```

The tracer writes two kinds of lines: an `I` line whenever a warp-instruction leaves the issue stage (workgroup, warp, PC, mask, and whether and where it will write), and a `W` line whenever the register file is written (warp, register, mask, eight lane values):

```systemverilog
always @(posedge clk) begin
    if (!rst_n) begin
        cycle <= 0;
    end else begin
        cycle <= cycle + 1;
        if (issue_valid)
            $fwrite(fd, "I %0d %0d %0d %h %h %0d %0d\n",
                    cycle, wgid, issue_warp, issue_pc, issue_mask, issue_we, issue_rd);
        if (wb_valid && wb_rd != 5'd0)
            $fwrite(fd, "W %0d %0d %0d %0d %h %h %h %h %h %h %h %h %h\n",
                    cycle, wgid, wb_warp, wb_rd, wb_mask,
                    wb_data[31:0],    wb_data[63:32],   wb_data[95:64],   wb_data[127:96],
                    wb_data[159:128], wb_data[191:160], wb_data[223:192], wb_data[255:224]);
        if (issue_valid || wb_valid)
            $fflush(fd);    // the cocotb test reads the file while simulating
    end
end
```

Why two kinds of lines? Because the register writes of one warp do not arrive in program order. Chapter 28's scoreboard lets a warp issue an independent instruction while an older load waits for DRAM, so an `ADD` issued after an `LDW` can write back long before it. Writes to the *same* register stay in order, because the scoreboard holds an instruction whose destination has a write pending.

`read_rtl_trace` in `ember_sim.py` rebuilds program order the way a processor's **reorder buffer** retires instructions. It keeps a queue per warp. An `I` line appends an entry, complete at once if the instruction writes no register. A `W` line completes the oldest unfinished entry of that warp with the same destination register. Whenever the head of a queue is complete, it is emitted. The pipeline does not carry the raw instruction word to the issue stage, so the reader takes the program as an argument and fills in each entry's word from its PC. The result is a trace in the model's format, which `compare_traces` compares warp by warp, ignoring timing and the interleaving between warps:

```python
rtl = read_rtl_trace(TRACE_FILES, case.words, CODE_ADDR, offsets)   # this kernel only
msg = compare_traces(sim.trace, rtl, check_stores=False)
assert msg is None, f'seed {seed}: first mismatch\n{msg}'
```

`check_stores=False` is needed because the tracer does not record store data; final memory is compared instead. Because the `I` line carries the RTL decoder's own `we` and `rd`, a decoder that marks the wrong instructions as writing shows up as a destination mismatch. The reassembly also catches a write that matches no issued instruction (a load that writes back twice) and an instruction whose write never arrives (a lost write, or a workgroup reported finished while a load was in flight). With no RTL available, `read_rtl_trace` was tested the other way round: a test writes the model's trace in the tracer's format, delaying each register write by a random latency so that writes arrive out of order, reads it back and requires an exact match, then flips one bit and requires the mismatch to be reported.

![Figure 32.3: Comparing commit traces](images/ch32-trace-compare.svg)

*Figure 32.3: The model lists instructions in the order it issued them; the RTL, after reassembly, in the order they completed. The two orders differ between warps, so both traces are split by (workgroup, warp) and compared entry by entry. Here warp 1 of workgroup 0 matches up to instruction 16 and differs at instruction 17, `FADD r15`; the figure shows lane 3. PCs are relative to the start of `vadd`.*

The `random_programs` test runs `EMBER_COUNT` seeds from `EMBER_SEED` in one simulation and compares, for each, the reassembled trace and the final scratch memory. A regression loops over thousands of seeds, in parallel if machines are available, and records every failing seed. Short failing programs are easier to debug: rerunning a seed with a smaller `length` often still fails, and **delta debugging** automates the idea by deleting pieces of the program (keeping it legal) as long as it still fails.

### 32.6.3 Coverage: what did the tests actually do?

A thousand passing random tests say nothing about features the generator never produces. **Coverage** measures what was exercised, in two kinds. **Code coverage** is measured on the RTL by the simulator: which lines ran, which signals toggled, which branches were taken (Verilator's `--coverage`, viewed with `verilator_coverage`). It is cheap but weak, since a line can run without its result ever being checked. **Functional coverage** is a list of **bins** defined by the verification engineer, each a situation that must occur at least once. `ember_sim` counts such events as it runs, and `ember_randprog.py --coverage N` reports them for seeds 0 to N-1. This is the real output for 200 programs:

```text
$ python3 ember_randprog.py --coverage 200
every opcode issued                   48/48
opcode issued with a partial mask     46/46
BZ/BNZ outcome                         6/6
SIMT stack depth reached               8/16   missed: 9, 10, 11, 12, 13, 14, 15, 16
shared-memory passes per access        8/8
cache lines per full-warp LDW/STW      2/8    missed: 2, 3, 4, 5, 6, 7
```

Measuring found four holes in the first version of the generator. Two are fixed. It never produced `JMP` or `NOP`; now it sometimes jumps over a "poisoned" instruction, which would change a register if `JMP` fell through. And every shared-memory access had the worst possible bank conflicts, because each thread's 16-word slice started 16 words after the previous one, putting the same word of every lane in the same bank; slices are now spaced 16, 17, 18 or 20 words apart, giving 8-way, conflict-free, 2-way and 4-way patterns.

Two holes remain, visible in the report. Legal random programs never approach the 16-entry stack limit; that region, including the overflow error, is covered by directed tests in `test_simt.py`. And every full-warp global access touches 8 lines, because each thread owns a separate 64-byte slice (the lone "1 line" hit is the prologue's argument load); `vadd` and the matrix kernels cover coalescing. The method is the point: measure, find the hole, then steer the generator or add a directed test.

Model-side coverage measures the stimulus. Events that exist only in the RTL must be counted there, with `cover property` statements or cocotb monitors: an instruction delayed because its writeback slot was booked, a D-cache hit right after a refill, all eight arbiter ports requesting at once, `SOFT_RESET` written while the GPU is busy. **Coverage closure**, every bin hit or each miss explained, is part of the definition of done.

## 32.7 Debugging with waveforms

When a trace comparison fails, the procedure is the same every time.

1. **Take the first mismatch only.** Everything after it is probably a consequence. `compare_traces` stops at the first difference on purpose.
2. **Find the cycle.** Each reassembled RTL entry carries the cycle in which it issued, from the tracer's `I` line.
3. **Dump waves around it.** Waveform dumps of a whole GPU are large and slow to write, so rerun the failing seed with dumping on, or switch dumping on only near the cycle of interest. With `WAVES=1` the Makefile passes `--trace-fst` to Verilator, which then writes an FST file. FST is a compressed format; VCD is the larger, universal one.
4. **Work backward.** Open the dump in a viewer such as GTKWave or Surfer, and follow the wrong value back through the pipeline: writeback, execute, register read, scoreboard, issue.
5. **Fix, then keep the test.** Add the failing seed to the regression list, write a directed test for the situation, and, if possible, an assertion that would have caught the bug at its source.

Here is a hypothetical bug of a kind that is easy to make in a design like Ember's (it is not in Chapter 28's RTL; it illustrates the method), matching Figure 32.3. `vadd_end_to_end` fails at warp 1 of workgroup 0, instruction 17, `FADD r15, r13, r14`: lane 3 holds 40.0 where the model has 44.0, and other lanes are wrong too. The two `LDW` entries before it matched, so lane 3 correctly loaded 20.0 into `r13` and 24.0 into `r14`. But 40.0 is 20.0 + 20.0, and 20.0 is what lane 3's `r14` held *before* the load. So the `FADD` read `r14` too early. In the waveform at the `FADD`'s issue cycle, the register-file write of warp 1, r14 happens in that same cycle, and the scoreboard's pending bit is already low because it clears when the write is requested. The read reaches the block RAM on the same edge as the write, and the RAM returns the old contents. The fix is to clear the bit one cycle later or to forward write data to the read port. Then the regression keeps the test, a directed test uses a loaded register in the very next instruction with one warp running, and a new assertion forbids issuing while a source register is being written.

Some further habits save time:

- **Print disassembly, not hex.** `format_entry` accepts a disassembler, so the trace reads `FADD r15, r13, r14` instead of `81ed7000`.
- **Shake out reset problems.** Verilator is two-state and turns X into 0 or a random value (`--x-assign`, `--x-initial`). Running the tests both ways finds control state that should have been reset; Chapter 28 deliberately leaves data-path registers and storage arrays without reset. `read_rtl_trace` refuses lines containing X.
- **Make the failing test small** before opening the waveform: one workgroup, one warp, the shortest program that still fails.
- **Suspect the checker too.** If the RTL looks right, reread the spec; the model or the test may be wrong.

## 32.8 Onto the FPGA

Simulation is exact but slow. An RTL simulation of the whole GPU might run thousands to tens of thousands of cycles per second (an illustrative range), while the FPGA runs 100 million, with real DRAM timing, real clock domains and real I/O. Chip companies prototype on FPGAs, usually large multi-FPGA systems, to run drivers and real software long before silicon exists. Ember fits on one small board.

![Figure 32.4: Ember on the Arty A7-100T](images/ch32-fpga-system.svg)

*Figure 32.4: The FPGA system of Figure 30.5, with the debug paths added. A clocking wizard derives the 100 MHz core clock and the DDR3 controller's clocks from the board oscillator. The host reaches the control registers and DRAM through a UART-to-AXI bridge and an AXI interconnect, which also carries the GPU's own memory traffic to the DDR3 controller, crossing into the controller's clock domain. An ILA core, read out over JTAG through the same USB cable, watches signals inside `ember_top`.*

### 32.8.1 The board and the system

The Digilent Arty A7-100T carries an AMD (Xilinx) Artix-7 XC7A100T (`xc7a100tcsg324-1`), 256 MiB of DDR3L on a 16-bit bus, a 100 MHz oscillator, LEDs, buttons, and an FTDI FT2232H USB bridge that gives the PC two channels over one cable: JTAG, for bitstreams and debug cores, and a UART. [Section 30.7](30-assembling-the-chip.md) assembled the system around `ember_top`; in brief:

- **Clocking.** A clocking wizard configures an MMCM (mixed-mode clock manager) for the 100 MHz system clock and the input clocks of the DDR3 controller, including a 200 MHz reference clock for its I/O delay calibration.
- **DDR3.** AMD's Memory Interface Generator (MIG) creates a controller and PHY for the board's memory chip and pinout, with an AXI4 slave port; Digilent publishes the settings. It runs on its own user clock, `ui_clk`, and the interconnect's clock converter carries traffic across.
- **Interconnect.** Two masters (the bridge and Ember's `m_axi_` port), two slaves (Ember's registers and MIG), and the AXI4 to AXI4-Lite conversion.
- **Reset.** `rst_n` stays low until the button is released, the MMCM has locked and MIG has calibrated (Section 30.4).
- **LEDs.** A heartbeat (a counter bit), MIG's calibration-done, `STATUS.BUSY` and `STATUS.ERROR`: the first debugging tool on any board.

Chapter 30's address map puts DRAM at 0x0000_0000 (GPU address X is host address X) and Ember's registers at 0x4000_0000, the defaults of `UartAxiBackend`.

### 32.8.2 The UART-to-AXI bridge

The bridge turns bytes from the PC into AXI transactions. Its protocol is deliberately tiny, all fields little-endian, and `UartAxiBackend` in `ember_rt.py` implements the PC side:

| Command | Host sends | Bridge does | Bridge replies |
|---|---|---|---|
| Write | `'W'`, address (4 bytes), data (4 bytes) | AXI write: AW and W, waits for B | `'K'` if the response is OKAY, `'E'` otherwise |
| Read | `'R'`, address (4 bytes) | AXI read: AR, waits for R | the 4 data bytes |

The hardware is a UART receiver (sampling each bit in its middle with a clock at 16 times the baud rate), a transmitter, and a state machine: wait for a command byte, collect 4 or 8 more bytes, run the AXI transaction, reply, wait again. Unknown command bytes are ignored, and a timeout returns the machine to waiting if a byte is lost, so the host can flush and retry.

The bridge is slow. At 115,200 baud a byte takes 10 bit times; a write is 9 bytes out and 1 back, 0.87 ms for 4 bytes of data, about 4.6 KB/s. The two 4 MiB inputs of a million-element `vadd` would take half an hour. The cures: a higher baud rate on both sides (some platforms' serial APIs lack constants above 230,400 baud), a burst command, or, best, keeping bulk data on the board, with one kernel generating inputs in DRAM and another reducing outputs to a checksum.

### 32.8.3 Building the bitstream

Chapter 30's system is a vendor block design with `ember_top` added as an RTL module. For repeatable builds, export the block design as Tcl (`write_bd_tcl`) and run Vivado in batch mode. A sketch (not run for the book; file names are placeholders):

```tcl
# build.tcl: vivado -mode batch -source build.tcl
create_project -force ember build -part xc7a100tcsg324-1
add_files [glob ../ember-rtl/*.sv]                  ;# Vivado orders packages itself
source bd/system.tcl                                ;# recreates the block design
make_wrapper -files [get_files system.bd] -top -import
set_property top system_wrapper [current_fileset]
add_files -fileset constrs_1 constraints/arty_a7_100t.xdc

launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
open_run impl_1
file mkdir reports
report_utilization -hierarchical    -file reports/utilization_hier.rpt
report_utilization                  -file reports/utilization.rpt
report_timing_summary -max_paths 10 -file reports/timing_summary.rpt
report_cdc                          -file reports/cdc.rpt
```

The constraints are those of Section 30.7: one `create_clock` with a 10 ns period on the oscillator input, a false path for the asynchronous reset button, and pin locations copied from Digilent's master constraints file. The clocks generated by the MMCM and by MIG are derived automatically, and MIG adds its own DDR3 pin constraints.

An open-source path also exists for Artix-7: Yosys for synthesis and nextpnr-xilinx for place and route, on the Project X-Ray bitstream database (openXC7 packages them). It shows every step of the flow, but it has no MIG, so DDR3 would need another controller such as LiteDRAM from LiteX, and its timing analysis is less mature. Ember's build uses Vivado.

## 32.9 Reading the timing and utilization reports

### 32.9.1 Timing

Static timing analysis ([Chapter 26](26-hardware-design-methodology.md)) checks every path between flip-flops against the clock period. The first table of `timing_summary.rpt`, "Design Timing Summary", has the numbers that matter:

| Field | Meaning | What you want |
|---|---|---|
| WNS (worst negative slack) | slack of the worst setup path, in ns | ≥ 0 |
| TNS (total negative slack) | sum of the negative setup slacks of all failing endpoints | 0 |
| TNS Failing Endpoints | how many endpoints fail setup | 0 |
| WHS / THS | the same for hold checks | WHS ≥ 0, THS = 0 |

At 100 MHz a path has 10 ns minus clock uncertainty and skew. A WNS of −0.8 ns means the worst path needs about 10.8 ns: fix the RTL, or run near 92 MHz. A large TNS with a small WNS means many paths fail by a little, often one structure replicated many times, such as 32 FPU lanes. Persistent negative hold slack usually means a badly constrained clock crossing. If the summary does not say "All user specified timing constraints are met", the bitstream may seem to work, but it fails in ways that look like random logic bugs that no simulation reproduces.

`report_timing` lists the worst paths cell by cell. For Ember the likely candidates are:

- **FP32 addition and the single-cycle `MAD`** (Chapters 28 and 30): alignment shift, add, leading-zero count and normalization in too few stages. Split a stage and update the writeback reservation; the functional model needs no change.
- **The issue stage**: scoreboard, writeback-slot and barrier checks for 8 warps plus a round-robin pick, in one cycle. Computing each warp's "ready" bit a cycle earlier is the usual fix.
- **Block RAM outputs** feeding operand muxes directly; the BRAM's optional output register trades a pipeline stage for several nanoseconds.
- **Wide multiplexers and high fanout**: 512-bit line paths in the LSU and arbiter, control signals fanning out to 8 lanes. Replicating driver registers helps.

`report_cdc` lists every signal crossing between clock domains and whether a recognized synchronizer handles it. On Ember the only crossing should be the vendor clock converter between the 100 MHz domain and `ui_clk`. Do not hide crossings with broad `set_false_path` constraints; an unsynchronized crossing is a real bug that timing analysis would then stop reporting.

### 32.9.2 Utilization

[Chapter 27](27-specifying-our-gpu.md) and [Chapter 30](30-assembling-the-chip.md) estimated Ember's resources and promised the real numbers from Vivado's report. Because Vivado was not run for this book, we cannot print measured numbers. The table collects the estimates and shows where to find the real figures:

| Resource | Available on XC7A100T | Chapter 27 estimate | Chapter 30 estimate | Where in `utilization.rpt` |
|---|---|---|---|---|
| LUTs | 63,400 | not estimated | 40,000 to 60,000 | Slice Logic: Slice LUTs |
| Flip-flops | 126,800 | not estimated | 30,000 to 45,000 | Slice Logic: Slice Registers |
| Block RAM (36 Kb) | 135 | 72 to 84 | 64, up to 128 if the caches use block RAM | Memory: Block RAM Tile |
| DSP48E1 | 240 | about 160 | about 160 | DSP: DSPs |

`utilization_hier.rpt` splits each number by module. Watch block RAM (the register files alone take 48 blocks, and an ILA needs more), the DSP count (far above 160 means unintended multipliers, far below means multipliers built from LUTs), and LUTs: above roughly 70 to 80% of the device, routing and timing get much harder. Chapter 30's plan is the practical one: build `NUM_CORES = 1` first, read the report, then scale to 2 and 4 cores while there is room.

## 32.10 Bring-up: from CONFIG to vadd

When a new design first meets hardware, everything can be wrong at once: bitstream, clocks, pins, bridge, DRAM, GPU. **Bring-up** tests one new thing at a time, so each step relies only on steps that passed, and a failure points at the newest layer.

```mermaid
flowchart TD
    A["1. Bitstream loads, heartbeat LED blinks"] --> B["2. MIG calibration done"]
    B --> C["3. UART bridge answers a read"]
    C --> D["4. CONFIG reads 0x01080804, STATUS reads 0"]
    D --> E["5. KERNEL_PC write and read back"]
    E --> F["6. DRAM pattern test passes"]
    F --> G["7. EXIT-only kernel: DONE, CYCLES > 0"]
    G --> H["8. Store kernel: one known word in DRAM"]
    H --> I["9. Error paths: ERROR_CODE 4 and 2, SOFT_RESET recovers"]
    I --> J["10. vadd on one warp"]
    J --> K["11. vadd on many workgroups, matches ember_sim"]
    K --> L["12. All kernels and random programs"]
    X["Any step fails"] --> Y["Reproduce in simulation, or probe with the ILA"]
```

*Figure 32.5: The bring-up ladder. Each step adds one layer: the FPGA configuration and clocks, the DDR3 controller, the host link, the register interface, the DRAM path, kernel dispatch, memory writes from the GPU, the error paths, and finally real kernels.*

This is Chapter 30's checklist, split further. Calibration comes first because `ember_top` is held in reset until MIG has calibrated; register tests come before DRAM because a register access crosses fewer blocks.

| Step | How | Expected | If it fails, suspect |
|---|---|---|---|
| 1 | Program over JTAG from the Vivado hardware manager | heartbeat LED blinks | clock pin, MMCM not locked, reset polarity |
| 2 | calibration LED | on, within a second of configuration | DDR3 settings in MIG, its input clocks, MIG reset |
| 3 | `be.reg_read(0x20)` returns anything | 4 bytes arrive | serial port name, baud rate, TX/RX pins swapped, bridge state machine |
| 4 | `be.reg_read(0x20)`, `be.reg_read(0x04)` | `0x01080804`, then 0 | address map (`ctrl_base`), AXI4-Lite conversion, `ember_host_if` read mux |
| 5 | write then read `KERNEL_PC` (0x08) | same value | write path: AW/W handshake, `WSTRB` handling |
| 6 | write and read patterns at several addresses across 256 MiB | all match | `dram_base`, interconnect address decoding, clock converter |
| 7 | kernel `0xFC000000` (`EXIT`), 1 workgroup of 8 | `STATUS` = DONE, `CYCLES` small but > 0 | dispatcher, instruction fetch from DRAM, I-cache fill |
| 8 | kernel that stores 0x12345678 to an address from its arguments | the word appears | `S2R %args`, `LDW`, `STW` path to DRAM |
| 9 | launch with `WG_SIZE` = 12; then a kernel `0x64000000` (opcode 0x19); `SOFT_RESET` after each; then step 7 again | `ERROR_CODE` 4, then 2, then DONE | launch checks, error reporting, soft reset |
| 10 | `vadd`, n = 8, 1 workgroup of 8 | 8 correct sums | FPU, divergence (`SSY`/`BZ`/`SYNC`), D-cache |
| 11 | `vadd`, n = 65,536, 1,024 workgroups of 64 | bitwise equal to `ember_sim` | multi-core dispatch, arbitration, DRAM under load |
| 12 | the kernel suite and random programs through `UartAxiBackend` | all equal to `ember_sim` | whatever simulation did not reach |

Steps 7 to 9 use kernels of at most six words, checked on `ember_sim` first. The store kernel:

```text
        S2R   r5, %args
        LDW   r6, 0(r5)             ; address to write
        LI    r7, 0x12345678
        STW   r7, 0(r6)
        EXIT
```

Steps 3 to 6 need only the backend; from step 7 the runtime does the work. A session might look like this (a sketch, not run):

```python
from ember_rt import Device, UartAxiBackend

be = UartAxiBackend('/dev/ttyUSB1', baud=115200)    # the port name differs per OS
assert be.reg_read(0x20) == 0x01080804                # step 4: CONFIG
be.reg_write(0x08, 0x12345678)                        # step 5: KERNEL_PC loopback
assert be.reg_read(0x08) == 0x12345678
for base in (0x0010_0000, 0x0400_0000, 0x0FFF_F000):  # step 6: spread across 256 MiB
    pattern = bytes((base >> 12) + i & 0xFF for i in range(256))
    be.mem_write(base, pattern)
    assert be.mem_read(base, 256) == pattern

dev = Device(be)                                      # reads CONFIG, sets up the heap
kernel = dev.load_kernel(open('kernels/vadd.s').read())
...                                                   # steps 10 and 11 as in Chapter 31
```

Step 11 is also the first real performance measurement. For n = 65,536, `vadd` moves 786 KB, at least 0.6 ms or about 60,000 cycles at [Chapter 27](27-specifying-our-gpu.md)'s 1.3 GB/s peak, and issues 22 warp-instructions for each of 8,192 warps, at least 45,000 cycles on 4 cores. `CYCLES` shows how far the chip is from these bounds: the gap is latency the warps failed to hide.

## 32.11 Looking inside: integrated logic analyzers

When a kernel fails on the board but passes in simulation, the cause is in what simulation did not model: DRAM timing, a clock crossing, a constraint, or a workload too long to simulate. An **integrated logic analyzer** (ILA) is a debug core compiled into the design. It records chosen signals into block RAM at full clock rate around a trigger condition and hands the samples over JTAG to the hardware manager as a waveform. AMD calls it the ILA; Intel's equivalent is Signal Tap; LiteX has LiteScope. In Vivado, either mark signals with the `mark_debug` attribute and connect them in the "Set Up Debug" step after synthesis, or instantiate an ILA IP in the RTL. The costs are real:

- **Block RAM.** The samples are stored on chip. 256 bits sampled 4,096 times is 1 Mbit, about 29 of the 36 Kb blocks, and Ember leaves only about 50 free.
- **Timing.** Probes lengthen routes and add fanout; a design that met timing can fail with an ILA. Probe registered signals where possible.
- **Visibility.** You see only what you probed, and only around the trigger. Rebuilding to probe something else costs a full build.

Good triggers for Ember are `STATUS.ERROR` rising (with the trigger at the end of the window, to see what led up to it), `issue_pc` equal to an address on a given core and warp, a memory request in a given address range (a stray store), and `m_axi_arvalid` high for too many cycles (a hang). A useful probe set for one core: the issue-stage signals (warp, PC, mask), the write-port signals (warp, register, one lane's data), the LSU's handshakes and the dispatcher's state. A **VIO** (virtual input/output) core complements the ILA by letting the hardware manager read and drive signals by hand without rebuilding.

The model says what the chip should have written; the ILA shows what it did at the cycle it diverged. A natural extension for Ember v2 is a small hardware trace buffer that keeps the last few hundred commits in block RAM, readable through the control registers, so that the comparison of Section 32.6 also works on the board, on workloads far too long to simulate.

## Key Takeaways

- Verification usually costs more effort than design. Ember's golden model, `ember_sim.py`, turns "is the RTL correct?" into a mechanical comparison of register writes and memory contents.
- Test at several levels: unit tests with exact inputs for each module, assertions that check internal rules every cycle, and chip-level tests that drive the GPU through its real AXI4-Lite interface with a DRAM model on its memory port.
- cocotb lets the same Python model act as the checker inside the HDL simulator; a unit test of `ember_alu` calls `ember_sim.alu` directly.
- Random programs must be legal and independent of timing and undefined state, or they produce false mismatches. Commit traces, rebuilt into program order like a reorder buffer, locate the first wrong instruction.
- Coverage shows what the tests exercised, not whether they passed. Ember's report exposed generator holes, two fixed and two left to directed tests.
- Debug from the first mismatch: find the cycle, dump waves around it, work backward, then keep the seed, add a directed test, and add an assertion.
- On the FPGA, Ember needs clocking, MIG for DDR3 with its own clock domain, an AXI interconnect and a UART-to-AXI bridge. Positive WNS and a clean `report_cdc` are preconditions for trusting any hardware result.
- Bring up one layer at a time, from `CONFIG` = 0x01080804 to `vadd` matching the model, and use an ILA when the board and simulation disagree.

## Check Your Understanding

1. The random-program generator gives each thread its own slice of global and shared memory. What would go wrong if two threads in different warps stored to the same word, even though the RTL and the model were both correct?
   <details><summary>Answer</summary>

   The final value of the word, and the values that later loads return, would depend on which warp's store happened last. The RTL and the model schedule warps differently (and the RTL's order depends on cache misses and DRAM timing), so the two could legitimately produce different results. The comparison would report a mismatch with no bug in either. Test programs for golden-model comparison must give the same result under every legal interleaving; the test suite checks this by running each program under round-robin and random scheduling on the model.

   </details>

2. Why does the RTL tracer record issue events and register writes separately instead of writing one line per instruction when it writes back?
   <details><summary>Answer</summary>

   Writebacks of one warp do not occur in program order. A warp can issue an independent `ADD` while an older `LDW` waits for DRAM, so the `ADD` writes first. Instructions that write no register (branches, `SSY`, `SYNC`, stores) have no writeback at all. Recording issue events gives the program order, the PC and the active mask of every instruction; recording writes gives the values. `read_rtl_trace` matches each write to the oldest unfinished instruction of the same warp with the same destination register (the scoreboard guarantees there is only one) and emits instructions in order once complete, like a reorder buffer.

   </details>

3. A test shows WNS = −1.2 ns and TNS = −850 ns at 100 MHz, and the worst paths all end in the FPU normalization logic. What do these numbers say, and what are two ways to fix it?
   <details><summary>Answer</summary>

   The worst path needs about 11.2 ns, so the design as built would run reliably only at about 89 MHz. A TNS that is hundreds of times the WNS means hundreds of endpoints fail, consistent with the same FPU structure replicated across 32 lanes. Fixes: split the normalization over two pipeline stages (FPU latency grows from 4 to 5, so the writeback reservation of Chapter 28 must change; the functional model needs no change), or speed up the stage, for example by computing the leading-zero count in parallel with the addition. Lowering the clock is the third option; it is valid but changes Ember's peak numbers.

   </details>

4. Bring-up step 4 (`CONFIG` reads 0x01080804) passes, but step 6 (DRAM patterns) fails: writing a word also changes the word 4 MiB below it. Which layers are proven, and where would you look?
   <details><summary>Answer</summary>

   Steps 1 to 5 prove the bitstream, the clocks, MIG calibration, the UART bridge and the AXI4-Lite path to the registers. A consistent aliasing pattern points at address bits: an address line missing or swapped between the interconnect and MIG (a wrong address width in the interconnect configuration, or the wrong `dram_base` offset in the backend), or a wrong row or column setting in the MIG configuration. Random corruption would point at timing or calibration instead. Probing `m_axi_araddr` and MIG's AXI address with the ILA while reading one word would show which address actually reaches the controller.

   </details>

5. 200 random programs reach SIMT stack depths 1 to 8 but never 9 to 16. Is that a problem, and what should be done about it?
   <details><summary>Answer</summary>

   It is a coverage hole: stack entries 9 to 16 and the overflow error (ERROR 1 on the 17th push) are never exercised. Letting the generator nest deeper helps only a little: it must keep a worst-case bound of 16 to stay legal, random programs rarely hit their worst case, and the overflow itself is an error, which "legal by construction" excludes. Directed tests close it: programs that nest divergent branches to exactly 16 entries and check the results, and one that pushes a 17th entry and expects `ERROR_CODE` 1. `test_simt.py` has such tests for the model, and the same programs run on the RTL, with a `cover property` on the stack confirming the depths were reached.

   </details>

## Further Reading

- Chris Spear and Greg Tumbush, *SystemVerilog for Verification: A Guide to Learning the Testbench Language Features*, 3rd edition, Springer, 2012. Testbench structure, constrained-random stimulus and functional coverage.
- Eduard Cerny, Surrendra Dudani, John Havlicek and Dmitry Korchemny, *SVA: The Power of Assertions in SystemVerilog*, 2nd edition, Springer, 2015. The assertion language in depth.
- Bruce Wile, John C. Goss and Wolfgang Roesner, *Comprehensive Functional Verification: The Complete Industry Cycle*, Morgan Kaufmann, 2005. How verification is organized on real processor projects.
- IEEE Std 1800-2017, *IEEE Standard for SystemVerilog*. The language reference, including SVA and coverage.
- Arm, *AMBA AXI and ACE Protocol Specification* (IHI 0022). The AXI4 and AXI4-Lite channels and handshake rules.
- The cocotb project documentation, and the `cocotbext-axi` package by Alex Forencich, for the AXI models used in Section 32.5.
- AMD, *7 Series FPGAs Memory Interface Solutions* (UG586), *Vivado Design Suite User Guide: Programming and Debugging* (UG908) and *UltraFast Design Methodology Guide* (UG949). MIG, the ILA, and timing closure.
- Digilent, *Arty A7 Reference Manual*. The board's clocks, memory, USB bridge and pins.

---

[← Previous: Software for Our GPU](31-software-for-our-gpu.md) · [Index](README.md) · [Next: Toward Silicon and Beyond →](33-toward-silicon.md)
