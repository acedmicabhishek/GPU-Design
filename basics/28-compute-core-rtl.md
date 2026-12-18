# Chapter 28: Building the Compute Core in RTL

> **Part VII: Designing Our Own GPU** · [← Previous: Specifying Our GPU](27-specifying-our-gpu.md) · [Index](README.md) · [Next: Building the Memory Subsystem in RTL →](29-memory-subsystem-rtl.md)

This chapter turns the core of the Ember specification into synthesizable SystemVerilog. We build every block of one compute core: the decoder, the fetch unit and the per-warp instruction buffers, the scoreboard and the warp scheduler, the replicated register file, the integer ALU, a four-stage FP32 unit, and the branch unit with its SIMT stacks. Then we wire them together into `ember_core`, with the barrier, `EXIT` and error logic that sits between them. The memory side of the core (the load/store unit, shared memory and the L1 data cache) is the subject of [Chapter 29](29-memory-subsystem-rtl.md); here it appears only as an instance in the core. Every listing is complete unless the text says otherwise, and the code follows [Chapter 27](27-specifying-our-gpu.md) exactly: same opcodes, same encodings, same pipeline stages, same divergence rules.

**What you'll learn**

- How a six-stage SIMT pipeline (F, D, I, R, X, W) maps onto a handful of small RTL modules with valid/ready interfaces.
- How a scoreboard and a writeback reservation register let one in-order issue stage feed units with different latencies without ever colliding on the register-file write port.
- How to build a 3-read, 1-write register file out of block RAMs by keeping three copies.
- How an FP32 fused multiply-add datapath works stage by stage: multiply, align, add, normalize, round to nearest even, flush to zero.
- How the SIMT stack implements `SSY`, `BZ`, `BNZ` and `SYNC` in a few dozen lines, and how the core detects errors and finishes a workgroup.

---

## 28.1 From specification to modules

Chapter 27 described the core as a pipeline; RTL needs a list of modules with exact ports. Table 28.1 is that list. Each module is small enough to read in one sitting, and each one corresponds to a stage or a unit of the specification.

| Module | Stage | What it does |
|---|---|---|
| `ember_pkg` | all | Parameters, opcode enum, decoded-instruction struct, error codes, FP helpers |
| `ember_fetch` | F | Picks a warp that needs an instruction, sends its PC to the I-cache |
| `ember_decode` | D | Turns a 32-bit instruction word into a `decoded_t` struct |
| `ember_scoreboard` | I | One pending-write bit per register per warp |
| `ember_scheduler` | I | Picks one ready warp per cycle; books writeback slots |
| `ember_regfile` | R, W | 8 lane slices × 3 block-RAM copies; 3 reads and 1 write per cycle |
| `ember_alu` | X | Integer operations, one cycle, one per lane |
| `ember_fpu` (`ember_fp_fma`, `ember_fp_misc`) | X | FP32 operations, four cycles, one per lane |
| `ember_simt_stack` | X | Branch unit: next PC, next active mask, SIMT stack per warp |
| `ember_core` | all | Warp table, pipeline registers, writeback mux, barrier, `EXIT`, errors |

*Table 28.1: The modules of one Ember core. The I-cache, LSU, shared memory and D-cache are in Chapter 29.*

`ember_fp_fma` and `ember_fp_misc` are two helper modules that Chapter 27's module list folds into `ember_fpu`; splitting them keeps each file readable.

![Figure 28.1: The Ember core datapath](images/ch28-core-datapath.svg)

*Figure 28.1: The core datapath. Fetch picks a warp, decode fills that warp's one-entry instruction buffer, the scheduler issues one warp per cycle, the register file delivers three operands per lane, and one of four units executes. ALU and FPU results take booked writeback slots; the LSU fills the free ones.*

### Coding conventions

All the RTL in Chapters 28 to 30 follows the same rules. Knowing them makes the listings faster to read.

- **SystemVerilog, synthesizable subset.** We use `always_ff` for flip-flops, `always_comb` for combinational logic, packages, enums, packed structs and packed arrays. There are no `initial` blocks in the design and no delays. The code is written for Verilator (lint and simulation) and the FPGA vendor's synthesis tool. Icarus Verilog supports less of SystemVerilog (packed arrays of structs and enum-typed ports in particular), so use Verilator for Chapter 32's tests.
- **Synchronous, active-low reset.** Every register that needs a reset value is written `if (!rst_n) ... else ...` inside `always_ff @(posedge clk)`. The reset is synchronized once, at the top level ([Chapter 30](30-assembling-the-chip.md)). Storage arrays and data-path registers that are always written before they are read have no reset; that lets synthesis map them to block RAM and saves wiring.
- **Defaults first in combinational blocks.** Every `always_comb` block assigns every output at its top before any `if` or `case`. A signal that is not assigned on some path would infer a latch; assigning defaults first rules that out.
- **valid/ready handshakes.** A transfer happens in a cycle where the sender's `valid` and the receiver's `ready` are both 1. The sender keeps its data stable while `valid` is 1 and `ready` is 0. Where a module needs no back-pressure (for example the FPU, whose slot was booked in advance), there is only a `valid`.
- **Lane vectors.** A `vec_t` holds one 32-bit value per lane; `x[3]` is lane 3. A `mask_t` holds one bit per lane.

## 28.2 The package

Everything that more than one module needs lives in `ember_pkg`: the chip parameters of Chapter 27, the opcode enum, the decoded instruction, the error codes, the special-register numbers, the memory-bus commands of Chapter 29 and four small FP32 helper functions.

```systemverilog
// ember_pkg.sv: parameters, opcodes and shared types for Ember v1
package ember_pkg;

  // ---------------- chip parameters (v1 defaults, Chapter 27) ----------------
  localparam int NUM_CORES = 4, WARP_SIZE = 8, NUM_WARPS = 8, NUM_REGS = 32, XLEN = 32;
  localparam int SIMT_DEPTH  = 16;              // SIMT stack entries per warp
  localparam int LINE_BYTES  = 64;              // cache line size
  localparam int LINE_BITS   = LINE_BYTES * 8;  // 512
  localparam int CACHE_LINES = 64;              // 4 KiB / 64 B, for both L1 caches
  localparam int SMEM_BYTES  = 16384;           // shared memory per core
  localparam int SMEM_BANKS  = 8;
  localparam int VERSION     = 1;

  // ---------------- derived widths ----------------
  localparam int WID_W  = $clog2(NUM_WARPS);    // 3: warp slot number
  localparam int LANE_W = $clog2(WARP_SIZE);    // 3: lane number
  localparam int REG_W  = $clog2(NUM_REGS);     // 5: register number

  // ---------------- pipeline timing ----------------
  localparam int ALU_WB_SLOT = 3;   // ALU instruction issued in cycle t writes back in cycle t+3
  localparam int FPU_WB_SLOT = 6;   // FPU instruction issued in cycle t writes back in cycle t+6

  // ---------------- lane-parallel types ----------------
  typedef logic [WARP_SIZE-1:0]           mask_t;  // one bit per lane
  typedef logic [WARP_SIZE-1:0][XLEN-1:0] vec_t;   // one 32-bit value per lane; v[i] is lane i

  // ---------------- opcodes ----------------
  typedef enum logic [5:0] {
    OP_NOP  = 6'h00, OP_ADD  = 6'h01, OP_SUB  = 6'h02, OP_MUL  = 6'h03,
    OP_AND  = 6'h04, OP_OR   = 6'h05, OP_XOR  = 6'h06, OP_SHL  = 6'h07,
    OP_SHR  = 6'h08, OP_SRA  = 6'h09, OP_SLT  = 6'h0A, OP_SLTU = 6'h0B,
    OP_MIN  = 6'h0C, OP_MAX  = 6'h0D, OP_MAD  = 6'h0E, OP_SEQ  = 6'h0F,
    OP_ADDI = 6'h10, OP_ANDI = 6'h11, OP_ORI  = 6'h12, OP_XORI = 6'h13,
    OP_SHLI = 6'h14, OP_SHRI = 6'h15, OP_SRAI = 6'h16, OP_SLTI = 6'h17,
    OP_LUI  = 6'h18,
    OP_FADD = 6'h20, OP_FSUB = 6'h21, OP_FMUL = 6'h22, OP_FFMA = 6'h23,
    OP_FMIN = 6'h24, OP_FMAX = 6'h25, OP_FSLT = 6'h26, OP_FSEQ = 6'h27,
    OP_I2F  = 6'h28, OP_F2I  = 6'h29,
    OP_LDW  = 6'h30, OP_STW  = 6'h31, OP_LDS  = 6'h32, OP_STS  = 6'h33,
    OP_ATOMADD = 6'h34,
    OP_JMP  = 6'h38, OP_BZ   = 6'h39, OP_BNZ  = 6'h3A, OP_SSY  = 6'h3B,
    OP_SYNC = 6'h3C, OP_BAR  = 6'h3D, OP_S2R  = 6'h3E, OP_EXIT = 6'h3F
  } opcode_t;

  // execution unit that receives an instruction
  typedef enum logic [1:0] {
    UNIT_ALU = 2'd0, UNIT_FPU = 2'd1, UNIT_LSU = 2'd2, UNIT_CTRL = 2'd3
  } unit_t;

  // a decoded instruction, as held in a warp's instruction buffer
  typedef struct packed {
    opcode_t          op;
    unit_t            unit;
    logic [REG_W-1:0] rd;        // destination (meaningful only when we = 1)
    logic [REG_W-1:0] rs1;
    logic [REG_W-1:0] rs2;       // for STW/STS: the data register, taken from bits [25:21]
    logic [REG_W-1:0] rs3;
    logic             we;        // writes rd (never set when rd is r0)
    logic             use_rs1;
    logic             use_rs2;
    logic             use_rs3;
    logic [31:0]      imm;       // immediate, already sign-, zero- or shift-extended
    logic             illegal;   // opcode is not in the ISA
  } decoded_t;

  // ERROR_CODE values
  typedef enum logic [2:0] {
    ERR_NONE = 3'd0, ERR_STACK = 3'd1, ERR_ILLEGAL = 3'd2, ERR_ALIGN = 3'd3, ERR_LAUNCH = 3'd4
  } err_t;

  // special registers read by S2R (imm16)
  localparam logic [15:0] SR_TID  = 16'd0, SR_NTID = 16'd1, SR_WGID = 16'd2, SR_NWG   = 16'd3,
                          SR_LANE = 16'd4, SR_WARP = 16'd5, SR_CORE = 16'd6, SR_ARGS  = 16'd7,
                          SR_CLOCK = 16'd8;

  // commands on the internal memory bus (Chapter 29)
  typedef enum logic [1:0] { MEM_READ = 2'd0, MEM_WRITE = 2'd1, MEM_ATOMADD = 2'd2 } mem_cmd_t;

  // ---------------- FP32 helpers (denormal inputs count as zero) ----------------
  localparam logic [31:0] FP_NAN = 32'h7FC0_0000;   // the only NaN Ember ever produces
  localparam logic [31:0] FP_ONE = 32'h3F80_0000;   // 1.0

  function automatic logic fp_is_nan(input logic [31:0] x);
    return (x[30:23] == 8'hFF) && (x[22:0] != 23'd0);
  endfunction

  function automatic logic fp_is_inf(input logic [31:0] x);
    return (x[30:23] == 8'hFF) && (x[22:0] == 23'd0);
  endfunction

  function automatic logic fp_is_zero(input logic [31:0] x);   // zero or denormal
    return x[30:23] == 8'h00;
  endfunction

  function automatic logic [23:0] fp_sig(input logic [31:0] x); // significand with hidden 1
    return fp_is_zero(x) ? 24'd0 : {1'b1, x[22:0]};
  endfunction

endpackage
```

Three details matter later. First, `ALU_WB_SLOT = 3` and `FPU_WB_SLOT = 6` record the pipeline timing: an ALU instruction issued in cycle *t* writes the register file in cycle *t*+3 (R in *t*+1, X in *t*+2, W in *t*+3), and an FPU instruction in *t*+6 (four FPU cycles instead of one). The scheduler uses these numbers to book the write port. Second, `decoded_t` is a packed struct of 65 bits, so a warp's instruction buffer is a plain 65-bit register. Third, `fp_is_zero` treats every number with exponent field 0 as zero. That is Ember's flush-to-zero rule for inputs (Section 28.8).

## 28.3 Decode

The decoder is pure combinational logic: one 32-bit word in, one `decoded_t` out. It extracts the register fields at their fixed positions (Chapter 27, Section 27.6), chooses how to extend the immediate, and sets the flags the rest of the pipeline needs: which unit executes the instruction, which source registers it reads and whether it writes `rd`.

```systemverilog
// ember_decode.sv: instruction word -> decoded_t (purely combinational)
module ember_decode
  import ember_pkg::*;
(
  input  logic [31:0] inst,
  output decoded_t    d
);
  logic [31:0] sext16, zext16, sext26, shamt5;

  assign sext16 = {{16{inst[15]}}, inst[15:0]};   // ADDI, SLTI, loads, stores, branches, SSY
  assign zext16 = {16'h0000, inst[15:0]};         // ANDI, ORI, XORI, LUI, S2R
  assign sext26 = {{6{inst[25]}}, inst[25:0]};    // JMP
  assign shamt5 = {27'd0, inst[4:0]};             // SHLI, SHRI, SRAI

  always_comb begin
    d     = '0;                                   // every field has a value: no latches
    d.op  = opcode_t'(inst[31:26]);
    d.rd  = inst[25:21];
    d.rs1 = inst[20:16];
    d.rs2 = inst[15:11];
    d.rs3 = inst[10:6];

    case (d.op)
      // ---------------- integer, R and R4 formats ----------------
      OP_ADD, OP_SUB, OP_MUL, OP_AND, OP_OR, OP_XOR, OP_SHL, OP_SHR, OP_SRA,
      OP_SLT, OP_SLTU, OP_MIN, OP_MAX, OP_SEQ: begin
        d.unit = UNIT_ALU; d.we = 1'b1; d.use_rs1 = 1'b1; d.use_rs2 = 1'b1;
      end
      OP_MAD: begin
        d.unit = UNIT_ALU; d.we = 1'b1; d.use_rs1 = 1'b1; d.use_rs2 = 1'b1; d.use_rs3 = 1'b1;
      end
      // ---------------- integer, I format ----------------
      OP_ADDI, OP_SLTI: begin
        d.unit = UNIT_ALU; d.we = 1'b1; d.use_rs1 = 1'b1; d.imm = sext16;
      end
      OP_ANDI, OP_ORI, OP_XORI: begin
        d.unit = UNIT_ALU; d.we = 1'b1; d.use_rs1 = 1'b1; d.imm = zext16;
      end
      OP_SHLI, OP_SHRI, OP_SRAI: begin
        d.unit = UNIT_ALU; d.we = 1'b1; d.use_rs1 = 1'b1; d.imm = shamt5;
      end
      OP_LUI: begin                               // the ALU places imm in the upper half
        d.unit = UNIT_ALU; d.we = 1'b1; d.imm = zext16;
      end
      OP_S2R: begin                               // imm selects the special register, 0..8
        if (inst[15:0] <= 16'd8) begin
          d.unit = UNIT_ALU; d.we = 1'b1; d.imm = zext16;
        end else begin
          d.unit = UNIT_CTRL; d.illegal = 1'b1;   // unknown special register: ERROR 2
        end
      end
      OP_NOP: d.unit = UNIT_ALU;
      // ---------------- floating point ----------------
      OP_FADD, OP_FSUB, OP_FMUL, OP_FMIN, OP_FMAX, OP_FSLT, OP_FSEQ: begin
        d.unit = UNIT_FPU; d.we = 1'b1; d.use_rs1 = 1'b1; d.use_rs2 = 1'b1;
      end
      OP_FFMA: begin
        d.unit = UNIT_FPU; d.we = 1'b1; d.use_rs1 = 1'b1; d.use_rs2 = 1'b1; d.use_rs3 = 1'b1;
      end
      OP_I2F, OP_F2I: begin
        d.unit = UNIT_FPU; d.we = 1'b1; d.use_rs1 = 1'b1;
      end
      // ---------------- memory ----------------
      OP_LDW, OP_LDS: begin                       // I format: rd = mem[rs1 + sext(imm)]
        d.unit = UNIT_LSU; d.we = 1'b1; d.use_rs1 = 1'b1; d.imm = sext16;
      end
      OP_STW, OP_STS: begin                       // S format: data register is in bits [25:21]
        d.unit = UNIT_LSU; d.rd = '0; d.rs2 = inst[25:21];
        d.use_rs1 = 1'b1; d.use_rs2 = 1'b1; d.imm = sext16;
      end
      OP_ATOMADD: begin                           // R format: address rs1, addend rs2, no offset
        d.unit = UNIT_LSU; d.we = 1'b1; d.use_rs1 = 1'b1; d.use_rs2 = 1'b1;
      end
      // ---------------- control ----------------
      OP_JMP:        begin d.unit = UNIT_CTRL; d.imm = sext26; end
      OP_BZ, OP_BNZ: begin d.unit = UNIT_CTRL; d.use_rs1 = 1'b1; d.imm = sext16; end
      OP_SSY:        begin d.unit = UNIT_CTRL; d.imm = sext16; end
      OP_SYNC, OP_BAR, OP_EXIT: d.unit = UNIT_CTRL;
      default:       begin d.unit = UNIT_CTRL; d.illegal = 1'b1; end   // reported as ERROR 2
    endcase

    if (d.rd == '0) d.we = 1'b0;                  // writes to r0 are ignored
  end
endmodule
```

The immediate is extended in four different ways, and getting this wrong is a classic source of bugs. Table 28.2 lists them.

| Extension | Instructions | Why |
|---|---|---|
| sign-extend 16 bits | `ADDI`, `SLTI`, `LDW`, `STW`, `LDS`, `STS`, `BZ`, `BNZ`, `SSY` | offsets and small constants can be negative |
| zero-extend 16 bits | `ANDI`, `ORI`, `XORI`, `LUI`, `S2R` | `LUI` + `ORI` must build any 32-bit constant |
| sign-extend 26 bits | `JMP` | long backward jumps |
| low 5 bits | `SHLI`, `SHRI`, `SRAI` | shift amount 0..31 |

*Table 28.2: Immediate extension in `ember_decode`.*

Two encodings deserve a second look. The S format of `STW` and `STS` keeps its *data* register in bits [25:21], where other formats keep `rd`. The decoder moves that field to `rs2` and clears `rd`, so every later stage sees "a store reads rs1 and rs2 and writes nothing". And a write to `r0` is turned into no write at all by the last line (`we = 0`); this keeps `r0` out of the scoreboard and the writeback booking.

**Worked example.** `LDW r6, 12(r5)` has opcode 0x30, rd = 6, rs1 = 5 and imm16 = 12. Its word is (0x30 << 26) | (6 << 21) | (5 << 16) | 12 = 0xC0000000 + 0x00C00000 + 0x00050000 + 0x000C = **0xC0C5000C**. The decoder produces `op = OP_LDW`, `unit = UNIT_LSU`, `rd = 6`, `rs1 = 5`, `use_rs1 = 1`, `we = 1` and `imm = 0x0000000C`.

Unknown opcodes are marked `illegal` and sent to the branch unit (`UNIT_CTRL`), which raises ERROR 2 when the instruction reaches X. An `S2R` with a special-register number above 8 is treated the same way. Detecting the error at X rather than at decode means that an illegal word that is fetched but never issued (for example after an `EXIT`) does no harm.

## 28.4 Fetch and the instruction buffers

Each warp has a **one-entry instruction buffer**: a valid bit, a decoded instruction and its PC. Fetch keeps the buffers full; issue empties them. The fetch unit picks, round-robin, a warp that is *eligible*: running, buffer empty, no error, and no control instruction in flight.

That last condition is how Ember avoids speculation. When a warp issues a control instruction (`JMP`, `BZ`, `BNZ`, `SSY`, `SYNC`, `BAR`, `EXIT`), the core sets the warp's `warp_wait_ctrl` bit. The warp is not fetched again until the instruction reaches X and the branch unit has computed the real next PC and mask. Nothing is ever fetched down a wrong path, so nothing ever has to be flushed. The cost is a bubble of a few cycles for that one warp, which the other warps hide.

```systemverilog
// ember_fetch.sv: F stage. Pick a warp that needs an instruction and fetch it from the I-cache.
module ember_fetch
  import ember_pkg::*;
(
  input  logic                       clk,
  input  logic                       rst_n,
  input  logic [NUM_WARPS-1:0]       eligible,   // running, buffer empty, PC known, no error
  input  logic [NUM_WARPS-1:0][31:0] pc,         // next PC of every warp
  // I-cache
  output logic                       ic_req_valid,
  input  logic                       ic_req_ready,
  output logic [31:0]                ic_req_addr,
  input  logic                       ic_resp_valid,
  input  logic [31:0]                ic_resp_inst,
  // to the decoder and the instruction buffers (D stage)
  output logic                       out_valid,
  output logic [WID_W-1:0]           out_wid,
  output logic [31:0]                out_pc,
  output logic [31:0]                out_inst,
  output logic                       busy        // a fetch is in flight
);
  logic                 inflight;                // request accepted, response not yet seen
  logic [WID_W-1:0]     inflight_wid;
  logic [31:0]          inflight_pc;
  logic [WID_W-1:0]     rr_ptr;                  // round-robin starting point
  logic [NUM_WARPS-1:0] cand;
  logic                 pick_valid;
  logic [WID_W-1:0]     pick;

  // a warp whose fetch is already in flight is not a candidate
  always_comb begin
    cand = eligible;
    if (inflight) cand[inflight_wid] = 1'b0;
  end

  // round-robin: first candidate at or after rr_ptr
  always_comb begin : rr_pick
    int idx;
    pick_valid = 1'b0;
    pick       = '0;
    for (int k = 0; k < NUM_WARPS; k++) begin
      idx = (int'(rr_ptr) + k) % NUM_WARPS;
      if (!pick_valid && cand[idx]) begin
        pick_valid = 1'b1;
        pick       = WID_W'(idx);
      end
    end
  end

  assign ic_req_valid = pick_valid;
  assign ic_req_addr  = pc[pick];

  // the I-cache answers in order with at most one request outstanding
  assign out_valid = ic_resp_valid;
  assign out_wid   = inflight_wid;
  assign out_pc    = inflight_pc;
  assign out_inst  = ic_resp_inst;
  assign busy      = inflight;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      inflight <= 1'b0;
      rr_ptr   <= '0;
    end else begin
      if (ic_resp_valid) inflight <= 1'b0;
      if (ic_req_valid && ic_req_ready) begin    // may coincide with the previous response
        inflight     <= 1'b1;
        inflight_wid <= pick;
        inflight_pc  <= pc[pick];
        rr_ptr       <= WID_W'(pick + 1'b1);
      end
    end
  end
endmodule
```

The fetch unit has at most one request in flight. The I-cache ([Chapter 29](29-memory-subsystem-rtl.md)) answers a hit one cycle after the request and can accept the next request in that same cycle, so with hits the fetch unit sends one request per cycle. A warp whose request is in flight is removed from the candidates, so the same warp is never fetched twice.

When the response arrives, the core writes the decoded instruction into the warp's buffer and advances the warp's PC by 4 (this is the D stage, in `ember_core`, Section 28.11).

## 28.5 Scoreboard, scheduler and writeback reservation

### The scoreboard

The scoreboard holds one bit per register per warp: 8 × 32 = 256 flip-flops. A bit is set when an instruction that writes the register issues and cleared when the register file is written.

```systemverilog
// ember_scoreboard.sv: one "write pending" bit per register per warp (8 x 32 bits)
module ember_scoreboard
  import ember_pkg::*;
(
  input  logic                               clk,
  input  logic                               rst_n,
  input  logic                               clear,      // new workgroup: nothing pending
  input  logic                               set_valid,  // issue of an instruction that writes rd
  input  logic [WID_W-1:0]                   set_wid,
  input  logic [REG_W-1:0]                   set_reg,
  input  logic                               clr_valid,  // register-file write (W stage)
  input  logic [WID_W-1:0]                   clr_wid,
  input  logic [REG_W-1:0]                   clr_reg,
  output logic [NUM_WARPS-1:0][NUM_REGS-1:0] pending
);
  always_ff @(posedge clk) begin
    if (!rst_n || clear) begin
      pending <= '0;
    end else begin
      if (clr_valid) pending[clr_wid][clr_reg] <= 1'b0;
      if (set_valid) pending[set_wid][set_reg] <= 1'b1;
    end
  end
endmodule
```

An instruction may issue only if none of its source registers is pending, which prevents read-after-write hazards, *and* its destination is not pending, which prevents write-after-write hazards. The second check matters because units have different latencies: without it, `LDW r4` (slow) followed by `ADD r4` (fast) could finish in the wrong order and leave the old value in `r4`. Write-after-read hazards cannot happen, because an issued instruction reads its operands in the very next cycle.

### The scheduler

The scheduler looks at all eight instruction buffers every cycle and computes, for each warp, whether its instruction is **ready**:

- the buffer holds an instruction, and the warp is running and not waiting at a barrier;
- no scoreboard hazard;
- the unit can take it: the LSU must not be busy, and an ALU or FPU instruction that writes a register needs its writeback slot free.

Among the ready warps it picks the first one at or after a rotating pointer (loose round-robin), and moves the pointer past the warp it picked.

```systemverilog
// ember_scheduler.sv: I stage. Issue one ready warp per cycle, loose round-robin.
module ember_scheduler
  import ember_pkg::*;
(
  input  logic                               clk,
  input  logic                               rst_n,
  input  logic                               halt,        // no workgroup, or an error: issue nothing
  input  logic [NUM_WARPS-1:0]               ib_valid,    // instruction buffer holds an instruction
  input  decoded_t [NUM_WARPS-1:0]           ib_inst,
  input  logic [NUM_WARPS-1:0]               blocked,     // at a barrier, or not running
  input  logic [NUM_WARPS-1:0][NUM_REGS-1:0] pending,     // scoreboard
  input  logic                               lsu_busy,    // LSU busy, or an LSU op on its way to it
  input  logic                               lsu_wb_wait, // LSU result waiting for the write port
  output logic                               issue_valid,
  output logic [WID_W-1:0]                   issue_wid
);
  logic [FPU_WB_SLOT:1] resv;                 // resv[k] = 1: write port taken k cycles from now
  logic [NUM_WARPS-1:0] hazard, unit_ok, ready;
  logic [WID_W-1:0]     rr_ptr;

  always_comb begin
    for (int w = 0; w < NUM_WARPS; w++) begin
      // scoreboard: no pending write to any source register or to the destination
      hazard[w] = (ib_inst[w].use_rs1 && pending[w][ib_inst[w].rs1]) ||
                  (ib_inst[w].use_rs2 && pending[w][ib_inst[w].rs2]) ||
                  (ib_inst[w].use_rs3 && pending[w][ib_inst[w].rs3]) ||
                  (ib_inst[w].we      && pending[w][ib_inst[w].rd]);
      // the unit must be free; a fixed-latency result also needs its writeback slot
      case (ib_inst[w].unit)
        UNIT_ALU: unit_ok[w] = !ib_inst[w].we || (!resv[ALU_WB_SLOT] && !lsu_wb_wait);
        UNIT_FPU: unit_ok[w] = !ib_inst[w].we || (!resv[FPU_WB_SLOT] && !lsu_wb_wait);
        UNIT_LSU: unit_ok[w] = !lsu_busy;
        default:  unit_ok[w] = 1'b1;          // UNIT_CTRL: the branch unit is never busy
      endcase
      ready[w] = ib_valid[w] && !blocked[w] && !hazard[w] && unit_ok[w] && !halt;
    end
  end

  // loose round-robin: the first ready warp at or after rr_ptr
  always_comb begin : rr_pick
    int idx;
    issue_valid = 1'b0;
    issue_wid   = '0;
    for (int k = 0; k < NUM_WARPS; k++) begin
      idx = (int'(rr_ptr) + k) % NUM_WARPS;
      if (!issue_valid && ready[idx]) begin
        issue_valid = 1'b1;
        issue_wid   = WID_W'(idx);
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      rr_ptr <= '0;
      resv   <= '0;
    end else begin
      resv <= resv >> 1;                      // every reservation moves one cycle closer
      if (issue_valid) begin
        rr_ptr <= WID_W'(issue_wid + 1'b1);
        // reserve slot t+3 (ALU) or t+6 (FPU); after this edge it is 1 cycle closer
        if (ib_inst[issue_wid].we && ib_inst[issue_wid].unit == UNIT_ALU) resv[ALU_WB_SLOT-1] <= 1'b1;
        if (ib_inst[issue_wid].we && ib_inst[issue_wid].unit == UNIT_FPU) resv[FPU_WB_SLOT-1] <= 1'b1;
      end
    end
  end
endmodule
```

### Booking the write port

Each lane slice of the register file has one write port, and three units want to use it. The ALU and the FPU have fixed latencies, so the scheduler can tell, at issue time, exactly in which cycle their result will reach W: three cycles later for the ALU, six for the FPU. The register `resv` is a small shift register of future write cycles. `resv[k] = 1` means "the write port is already taken *k* cycles from now". Every cycle it shifts right by one, because every booking comes one cycle closer. An ALU instruction may issue only if `resv[3]` is 0; when it issues, the scheduler sets the bit that will be `resv[3]` after the shift, which is `resv[2]`. FPU instructions use `resv[6]` and `resv[5]` in the same way.

The LSU's latency is not known in advance: a shared-memory access takes a few cycles, a cache miss takes dozens. So the LSU does not book anything. When its result is ready it raises `lsu_wb_valid`, and the writeback multiplexer lets it write in any cycle that neither the ALU nor the FPU uses. To make sure such a cycle comes, the scheduler stops issuing ALU and FPU instructions that write registers while `lsu_wb_valid` is 1. Bookings that already exist drain within six cycles, and then the LSU writes.

![Figure 28.2: Writeback reservation in action](images/ch28-writeback-timing.svg)

*Figure 28.2: An FFMA issued in cycle 0 books cycle 6. An ADD that becomes ready in cycle 3 would also write in cycle 6, so it waits one cycle and writes in cycle 7. A load whose data is ready in cycle 6 finds cycles 6 and 7 taken and writes in cycle 8.*

## 28.6 The register file

Each lane needs three reads per cycle (`rs1`, `rs2` and `rs3` for `MAD` and `FFMA`) and one write. FPGA block RAMs have at most two ports, so a single RAM cannot do this. The standard trick is **replication**: keep three identical copies, write all three with the same data, and give each copy its own read port. Each copy holds all 32 registers of all 8 warps for one lane: 256 words of 32 bits, addressed by `{warp, register}`.

```systemverilog
// ember_regfile.sv: 8 lane slices, each with 3 replicated copies (3 read ports, 1 write port)
module ember_regfile
  import ember_pkg::*;
(
  input  logic             clk,
  // read: addresses in the I stage, data valid in the R stage
  input  logic [WID_W-1:0] rd_wid,
  input  logic [REG_W-1:0] rs1,
  input  logic [REG_W-1:0] rs2,
  input  logic [REG_W-1:0] rs3,
  output vec_t             rdata1,
  output vec_t             rdata2,
  output vec_t             rdata3,
  // write (W stage): one register of one warp, lanes selected by wr_mask
  input  logic             we,
  input  logic [WID_W-1:0] wr_wid,
  input  logic [REG_W-1:0] wr_reg,
  input  mask_t            wr_mask,
  input  vec_t             wr_data
);
  localparam int DEPTH = NUM_WARPS * NUM_REGS;    // 256 words per copy
  localparam int AW    = WID_W + REG_W;           // 8 address bits: {warp, register}

  logic [AW-1:0] ra1, ra2, ra3, wa;
  logic          zero1, zero2, zero3;             // this read was of r0

  assign ra1 = {rd_wid, rs1};
  assign ra2 = {rd_wid, rs2};
  assign ra3 = {rd_wid, rs3};
  assign wa  = {wr_wid, wr_reg};

  always_ff @(posedge clk) begin
    zero1 <= (rs1 == '0);
    zero2 <= (rs2 == '0);
    zero3 <= (rs3 == '0);
  end

  for (genvar l = 0; l < WARP_SIZE; l++) begin : g_lane
    // three copies with identical contents; each infers one block RAM (256 x 32)
    logic [XLEN-1:0] copy1 [DEPTH];
    logic [XLEN-1:0] copy2 [DEPTH];
    logic [XLEN-1:0] copy3 [DEPTH];
    logic [XLEN-1:0] q1, q2, q3;
    logic            wen;

    assign wen = we && wr_mask[l] && (wr_reg != '0);

    always_ff @(posedge clk) begin
      if (wen) copy1[wa] <= wr_data[l];
      q1 <= copy1[ra1];
    end
    always_ff @(posedge clk) begin
      if (wen) copy2[wa] <= wr_data[l];
      q2 <= copy2[ra2];
    end
    always_ff @(posedge clk) begin
      if (wen) copy3[wa] <= wr_data[l];
      q3 <= copy3[ra3];
    end

    assign rdata1[l] = zero1 ? '0 : q1;           // r0 always reads 0
    assign rdata2[l] = zero2 ? '0 : q2;
    assign rdata3[l] = zero3 ? '0 : q3;
  end
endmodule
```

The reads are **synchronous**: the address is presented in the I stage (the scheduler's choice), and the data appears in the R stage. This is exactly how block RAM works, and it is why the pipeline has a separate R stage at all.

Register `r0` must read as zero. The RAM may contain anything at that address, so the module remembers, in a flip-flop next to each read port, whether the read was of `r0`, and replaces the RAM output with zero in that case. Writes to `r0` are already suppressed by the decoder; `wen` checks again so that the register file is correct on its own.

Can a read see a stale value because the same register is being written in the same cycle? No. The scoreboard bit of a register is cleared by the write, at the end of the W cycle, so an instruction that depends on it can issue at the earliest in the next cycle and reads the RAM after the write has happened. This is also why a dependent ALU instruction issues 4 cycles after its producer: issue in *t*, write in *t*+3, the consumer issues in *t*+4.

Each copy is a 256 × 32 memory, which fits in one 18 Kbit block RAM. Three copies times eight lanes make **24 block RAMs per core**, 96 for the chip.

## 28.7 The integer ALU

The ALU is one combinational function per lane. Its port list is fixed by the specification, because Chapter 32's unit tests drive it directly: an opcode, the three operands `a`, `b`, `c` (from `rs1`, `rs2`, `rs3`), the decoded immediate, and the result `y`. It handles opcodes 0x01 to 0x18; the core instantiates eight of them.

```systemverilog
// ember_alu.sv: one lane of the integer ALU (purely combinational)
module ember_alu
  import ember_pkg::*;
(
  input  ember_pkg::opcode_t op,
  input  logic [31:0]        a,     // rs1
  input  logic [31:0]        b,     // rs2
  input  logic [31:0]        c,     // rs3 (MAD only)
  input  logic [31:0]        imm,   // immediate, already extended by the decoder
  output logic [31:0]        y
);
  logic [31:0] prod;
  assign prod = a * b;              // low 32 bits of the product (MUL, MAD)

  always_comb begin
    case (op)
      OP_ADD:  y = a + b;
      OP_SUB:  y = a - b;
      OP_MUL:  y = prod;
      OP_AND:  y = a & b;
      OP_OR:   y = a | b;
      OP_XOR:  y = a ^ b;
      OP_SHL:  y = a << b[4:0];
      OP_SHR:  y = a >> b[4:0];
      OP_SRA:  y = $unsigned($signed(a) >>> b[4:0]);
      OP_SLT:  y = {31'd0, $signed(a) < $signed(b)};
      OP_SLTU: y = {31'd0, a < b};
      OP_MIN:  y = ($signed(a) < $signed(b)) ? a : b;
      OP_MAX:  y = ($signed(a) < $signed(b)) ? b : a;
      OP_MAD:  y = prod + c;
      OP_SEQ:  y = {31'd0, a == b};
      OP_ADDI: y = a + imm;
      OP_ANDI: y = a & imm;
      OP_ORI:  y = a | imm;
      OP_XORI: y = a ^ imm;
      OP_SHLI: y = a << imm[4:0];
      OP_SHRI: y = a >> imm[4:0];
      OP_SRAI: y = $unsigned($signed(a) >>> imm[4:0]);
      OP_SLTI: y = {31'd0, $signed(a) < $signed(imm)};
      OP_LUI:  y = {imm[15:0], 16'h0000};
      default: y = 32'd0;           // not an ALU opcode
    endcase
  end
endmodule
```

A few lines are worth a comment. `SRA` casts to signed so that `>>>` copies the sign bit, then back to unsigned. `MUL` keeps the low 32 bits of the product, which are the same for signed and unsigned operands. `MAD` computes `a × b + c` and keeps the low 32 bits. `LUI` places the 16-bit immediate in the upper half. The immediate forms (`ADDI` and so on) reuse the same operators with `imm` in place of `b`. `S2R` and `NOP` produce 0 here; `S2R`'s value comes from a separate multiplexer in the core (Section 28.11).

The 32 × 32 multiplier is the slowest part of the ALU. On a 7-series FPGA it maps onto DSP blocks (a 32 × 32 product needs several of them), and a one-cycle multiply-add at 100 MHz is a likely critical path. If timing fails, the fix is to give `MUL` and `MAD` an extra pipeline stage and a writeback slot of their own; the reservation scheme of Section 28.5 makes that a small change.

## 28.8 The floating-point unit

Ember's FP32 rules (Chapter 27) are simpler than full IEEE 754, and each simplification removes hardware:

- **One rounding mode:** round to nearest, ties to even (RNE).
- **Flush to zero (FTZ):** a denormal input is treated as a zero of the same sign, and a result too small to be a normal number becomes a zero of the result's sign.
- **No exception flags**, and **one NaN**: every NaN result is `0x7FC00000`.

### A floating-point number in hardware

A normal FP32 number has a sign *s*, an 8-bit biased exponent *e* (1 to 254) and a 23-bit fraction *f*. Its value is $(-1)^s \times 1.f \times 2^{e-127}$. The hidden leading 1 together with the fraction is the 24-bit **significand**. Exponent 255 encodes infinity (*f* = 0) or NaN (*f* ≠ 0); exponent 0 encodes zero and the denormals, which FTZ treats as zero.

### Multiplication

Multiplying two numbers multiplies the significands and adds the exponents: the sign is $s_a \oplus s_b$, the exponent is $e_a + e_b - 127$, and the significand is a 24 × 24 → 48-bit product. Because both significands lie in [1, 2), the product lies in [1, 4): its leading 1 is at bit 47 or bit 46. If it is at bit 47, the product is shifted right by one place and the exponent is increased by one. Then the 48 bits are rounded to 24.

**Example.** 1.5 × 1.5: both significands are 1.1 in binary; 1.1 × 1.1 = 10.01 = 2.25. The product is in [2, 4), so it is normalized to 1.001 × 2^1 and the result is 2.25 (0x40100000).

### Addition

Adding two numbers with different exponents needs an extra step first: **alignment**. The smaller number's significand is shifted right by the exponent difference, so that both have the same exponent. Then the significands are added (same signs) or subtracted (different signs; the smaller magnitude from the larger). The sum may have a carry out (shift right once) or, after a subtraction, leading zeros (shift left; this is **normalization**, and it needs a leading-zero counter). Finally the result is rounded.

**Example.** 1.5 + 2.25: 1.5 = 1.1 × 2^0 and 2.25 = 1.001 × 2^1. Align the smaller: 1.1 × 2^0 = 0.11 × 2^1. Add: 1.001 + 0.110 = 1.111, so the result is 1.111 × 2^1 = 3.75 (0x40700000). No normalization or rounding is needed.

### Rounding to nearest even

The exact result usually has more bits than fit. Three facts about the dropped bits decide the rounding: the **guard** bit G (the first bit below the kept bits), and whether anything below it is nonzero, the **sticky** bit S. RNE rounds up when G = 1 and S = 1 (more than half an ulp), and when G = 1, S = 0 and the last kept bit is 1 (exactly half, and rounding up makes the result even). Otherwise it truncates. In the RTL this is one line: `round_up = guard && (sticky || mant[0])`.

Three additions near 1.0 show the cases. One ulp (unit in the last place) of 1.0 is 2^-23.

| a | b | exact sum | G, S, last bit | result |
|---|---|---|---|---|
| 1.0 (0x3F800000) | 2^-24 (0x33800000) | 1 + ½ ulp | 1, 0, 0 | 0x3F800000 (tie, stay even) |
| 1 + 2^-23 (0x3F800001) | 2^-24 | (1 + 1 ulp) + ½ ulp | 1, 0, 1 | 0x3F800002 (tie, round up to even) |
| 1.0 | 1.5 × 2^-24 (0x33C00000) | 1 + ¾ ulp | 1, 1, 0 | 0x3F800001 (above half, round up) |

*Table 28.3: Round to nearest even. Results checked with the bit-accurate model described below.*

During alignment, bits shifted out of the smaller operand must not be lost: they are ORed into the sticky bit. Rounding can also overflow the significand (1.11…1 rounds up to 10.00…0), which bumps the exponent by one.

### One datapath for four instructions

`FADD`, `FSUB`, `FMUL` and `FFMA` share one **fused multiply-add** datapath that computes $x \times m + addend$ and rounds once:

- `FFMA a, b, c` = $a \times b + c$
- `FADD a, b` = $a \times 1.0 + b$
- `FSUB a, b` = $a \times 1.0 + (-b)$
- `FMUL a, b` = $a \times b + (-0.0)$

Adding −0.0 is exact for every value, including +0 (because +0 + (−0) = +0 under RNE) and −0. Multiplying by 1.0 is exact too. So one datapath gives correctly rounded results for all four instructions. Because `FFMA` rounds only once, its result can differ from a separate `FMUL` followed by `FADD`, which rounds twice; that is the point of a fused multiply-add.

![Figure 28.3: The four-stage FMA pipeline](images/ch28-fma-pipeline.svg)

*Figure 28.3: The fused multiply-add pipeline. Stage 1 multiplies the significands and classifies special values; stage 2 normalizes the product and aligns the smaller term; stage 3 adds or subtracts and counts leading zeros; stage 4 normalizes, rounds to nearest even, flushes tiny results to zero and packs the result.*

The datapath works with 48-bit significands, because the product of two 24-bit significands has 48 bits and the addend (shifted to 48 bits) must line up with it. Below the 48 bits it keeps a guard, a round and a sticky position, so each term is 51 bits wide during alignment. The four stages are:

1. **Multiply and classify.** Choose the multiplier inputs and the addend for the opcode. Multiply the 24-bit significands (DSP blocks). Compute the special cases from the inputs alone: NaN (any NaN input, ∞ × 0, or ∞ − ∞) and infinity.
2. **Normalize the product, order and align.** Put the product's leading 1 at bit 47. Compare the two terms by magnitude, call the larger one "big", and shift the smaller one right by the exponent difference, collecting the shifted-out bits in sticky. The shift is clamped at 52, beyond which the small term only contributes sticky.
3. **Add or subtract.** Add the 51-bit terms if the signs agree; otherwise subtract the small from the big, which can never go negative. The sum has 52 bits (the extra bit catches a carry); count the leading zeros of its lower 51 bits.
4. **Normalize, round, pack.** Shift left by the leading-zero count (or right by one on a carry out), round to nearest even, detect overflow (→ infinity) and underflow (→ signed zero), and assemble the 32-bit result. Special cases from stage 1 override everything.

```systemverilog
// ember_fp_fma.sv: one lane of FADD, FSUB, FMUL and FFMA. Four pipeline stages, one rounding.
//   Ember FP32 rules: round to nearest even; denormal inputs and results are flushed to zero;
//   no exception flags; every NaN result is 32'h7FC00000.
module ember_fp_fma
  import ember_pkg::*;
(
  input  logic        clk,
  input  opcode_t     op,     // OP_FADD, OP_FSUB, OP_FMUL or OP_FFMA (stage-1 input)
  input  logic [31:0] a,      // rs1
  input  logic [31:0] b,      // rs2
  input  logic [31:0] c,      // rs3 (FFMA only)
  output logic [31:0] y       // result, four cycles later
);
  // Every operation is  x * m + addend, rounded once:
  //   FADD: a * 1.0 + b     FSUB: a * 1.0 + (-b)     FMUL: a * b + (-0.0)     FFMA: a * b + c
  // Both terms become 48-bit significands M (leading 1 at bit 47) with a signed biased
  // exponent E, meaning M * 2^(E - 127 - 47).

  // ===================== stage 1: select operands, multiply, special cases =====================
  logic [31:0] ma, mb, ad;            // multiplier inputs and the addend
  logic        sx, x_nan, x_inf, r_nan, r_inf;

  always_comb begin
    ma = a;
    mb = (op == OP_FADD || op == OP_FSUB) ? FP_ONE : b;
    case (op)
      OP_FADD: ad = b;
      OP_FSUB: ad = {~b[31], b[30:0]};
      OP_FMUL: ad = 32'h8000_0000;    // -0.0: x + (-0) = x for every x, including +0 and -0
      default: ad = c;                // OP_FFMA
    endcase
    sx    = ma[31] ^ mb[31];
    x_nan = fp_is_nan(ma) || fp_is_nan(mb) ||
            (fp_is_inf(ma) && fp_is_zero(mb)) || (fp_is_zero(ma) && fp_is_inf(mb));   // inf * 0
    x_inf = (fp_is_inf(ma) || fp_is_inf(mb)) && !x_nan;
    r_nan = x_nan || fp_is_nan(ad) || (x_inf && fp_is_inf(ad) && (sx != ad[31]));      // inf - inf
    r_inf = (x_inf || fp_is_inf(ad)) && !r_nan;
  end

  logic               s1_sx, s1_sy, s1_nan, s1_inf, s1_inf_sign;
  logic signed [10:0] s1_ex, s1_ey;
  logic [47:0]        s1_p;           // exact product of the two significands
  logic [23:0]        s1_my;

  always_ff @(posedge clk) begin
    s1_sx       <= sx;
    s1_ex       <= $signed({3'b000, ma[30:23]}) + $signed({3'b000, mb[30:23]}) - 11'sd127;
    s1_p        <= fp_sig(ma) * fp_sig(mb);          // 24 x 24 -> 48 bits (DSP blocks)
    s1_sy       <= ad[31];
    s1_ey       <= $signed({3'b000, ad[30:23]});
    s1_my       <= fp_sig(ad);
    s1_nan      <= r_nan;
    s1_inf      <= r_inf;
    s1_inf_sign <= x_inf ? sx : ad[31];
  end

  // ===================== stage 2: normalize product, order by magnitude, align =====================
  logic [47:0]        mx, my, m_big, m_small;
  logic signed [10:0] ex, e_big, e_small, d;
  logic               x_zero, y_zero, x_big, s_big, s_small;
  logic [5:0]         sh;
  logic [102:0]       wide;
  logic [50:0]        f_big, f_small;  // 48-bit significand + guard, round, sticky

  always_comb begin
    // a product of two significands in [1,2) lies in [1,4): move its leading 1 to bit 47
    if (s1_p[47]) begin mx = s1_p;               ex = s1_ex + 11'sd1; end
    else          begin mx = {s1_p[46:0], 1'b0}; ex = s1_ex;          end
    my     = {s1_my, 24'd0};
    x_zero = (mx == '0);
    y_zero = (my == '0);
    // the term with the larger magnitude is "big"; a zero is always "small"
    x_big = y_zero || (!x_zero && ((ex > s1_ey) || ((ex == s1_ey) && (mx >= my))));
    if (x_big) begin
      m_big = mx; e_big = ex;    s_big = s1_sx; m_small = my; e_small = s1_ey; s_small = s1_sy;
    end else begin
      m_big = my; e_big = s1_ey; s_big = s1_sy; m_small = mx; e_small = ex;    s_small = s1_sx;
    end
    d  = e_big - e_small;
    sh = (m_small == '0 || d > 11'sd52) ? 6'd52 : d[5:0];
    // shift the small term right; everything that falls below the sticky position is ORed into it
    wide    = {m_small, 55'd0} >> sh;
    f_small = {wide[102:53], wide[52] | (|wide[51:0])};
    f_big   = {m_big, 3'b000};
  end

  logic               s2_sub, s2_sign, s2_both_zero, s2_zero_sign, s2_nan, s2_inf, s2_inf_sign;
  logic signed [10:0] s2_e;
  logic [50:0]        s2_fb, s2_fs;

  always_ff @(posedge clk) begin
    s2_fb        <= f_big;
    s2_fs        <= f_small;
    s2_e         <= e_big;
    s2_sign      <= s_big;
    s2_sub       <= s_big ^ s_small;
    s2_both_zero <= x_zero && y_zero;
    s2_zero_sign <= s1_sx & s1_sy;      // (-0) + (-0) = -0; every other exact zero sum is +0
    s2_nan       <= s1_nan;
    s2_inf       <= s1_inf;
    s2_inf_sign  <= s1_inf_sign;
  end

  // ===================== stage 3: add or subtract, count leading zeros =====================
  function automatic logic [5:0] lzc51(input logic [50:0] v);
    lzc51 = 6'd51;
    for (int i = 0; i < 51; i++) if (v[i]) lzc51 = 6'(50 - i);
  endfunction

  logic [51:0] sum;
  logic [5:0]  lz;

  always_comb begin
    sum = s2_sub ? ({1'b0, s2_fb} - {1'b0, s2_fs})    // never negative: big >= small
                 : ({1'b0, s2_fb} + {1'b0, s2_fs});
    lz  = lzc51(sum[50:0]);
  end

  logic [51:0]        s3_sum;
  logic [5:0]         s3_lz;
  logic signed [10:0] s3_e;
  logic               s3_sign, s3_both_zero, s3_zero_sign, s3_nan, s3_inf, s3_inf_sign;

  always_ff @(posedge clk) begin
    s3_sum       <= sum;
    s3_lz        <= lz;
    s3_e         <= s2_e;
    s3_sign      <= s2_sign;
    s3_both_zero <= s2_both_zero;
    s3_zero_sign <= s2_zero_sign;
    s3_nan       <= s2_nan;
    s3_inf       <= s2_inf;
    s3_inf_sign  <= s2_inf_sign;
  end

  // ===================== stage 4: normalize, round to nearest even, pack =====================
  logic [50:0]        n;
  logic signed [10:0] e_n, e_r;
  logic [23:0]        mant;
  logic               guard, sticky, round_up;
  logic [24:0]        m25;
  logic [22:0]        frac;
  logic [31:0]        result;

  always_comb begin
    if (s3_sum[51]) begin              // carry out: shift right once; the lost bit joins sticky
      n   = {s3_sum[51:2], s3_sum[1] | s3_sum[0]};
      e_n = s3_e + 11'sd1;
    end else begin                     // shift left until the leading 1 is at bit 50
      n   = s3_sum[50:0] << s3_lz;
      e_n = s3_e - $signed({5'd0, s3_lz});
    end
    mant     = n[50:27];               // 24 bits, hidden 1 included
    guard    = n[26];                  // first bit below the result
    sticky   = |n[25:0];               // anything nonzero further down
    round_up = guard && (sticky || mant[0]);   // above half, or exactly half and odd
    m25      = {1'b0, mant} + 25'(round_up);
    if (m25[24]) begin frac = m25[23:1]; e_r = e_n + 11'sd1; end   // 1.11..1 rounded up to 10.00..0
    else         begin frac = m25[22:0]; e_r = e_n;          end

    if (s3_nan)               result = FP_NAN;
    else if (s3_inf)          result = {s3_inf_sign, 8'hFF, 23'd0};
    else if (s3_both_zero)    result = {s3_zero_sign, 31'd0};
    else if (s3_sum == '0)    result = 32'd0;                     // exact cancellation: +0
    else if (e_r >= 11'sd255) result = {s3_sign, 8'hFF, 23'd0};   // overflow: infinity
    else if (e_r <= 11'sd0)   result = {s3_sign, 31'd0};          // below 2^-126: flush to zero
    else                      result = {s3_sign, e_r[7:0], frac};
  end

  always_ff @(posedge clk) y <= result;
endmodule
```

One subtle point is the exponent range in stage 4. The exponent is carried as an 11-bit signed number, so intermediate values far above 255 or below 0 are represented exactly. FTZ is decided *after* rounding: a result whose rounded exponent is 0 or less becomes zero. (IEEE 754 allows tininess to be detected before or after rounding; Ember chooses after, and the reference simulator of [Chapter 31](31-software-for-our-gpu.md) must use the same rule.)

### The other FP instructions

`FMIN`, `FMAX`, `FSLT`, `FSEQ`, `I2F` and `F2I` need no adder, so they live in a separate combinational module, `ember_fp_misc`. Their rules:

- `FSLT`/`FSEQ` return 1 or 0. Any comparison with a NaN is false. +0 and −0 are equal; denormals compare as zero.
- `FMIN`/`FMAX` return the other operand if one is NaN, and the canonical NaN if both are. They order −0 below +0.
- `I2F` converts a signed integer with RNE (integers above 2^24 may not be exact).
- `F2I` truncates toward zero, saturates out-of-range values to the largest or smallest int32, and converts NaN to 0.

```systemverilog
// ember_fp_misc.sv: one lane of FMIN, FMAX, FSLT, FSEQ, I2F and F2I (combinational)
module ember_fp_misc
  import ember_pkg::*;
(
  input  opcode_t     op,
  input  logic [31:0] a,      // rs1
  input  logic [31:0] b,      // rs2
  output logic [31:0] y
);
  function automatic logic [5:0] lzc32(input logic [31:0] v);
    lzc32 = 6'd32;
    for (int i = 0; i < 32; i++) if (v[i]) lzc32 = 6'(31 - i);
  endfunction

  logic [31:0] ac, bc;              // inputs with denormals flushed to signed zero
  logic        a_nan, b_nan, both_zero, a_lt_b;
  logic        i_neg;               // I2F
  logic [31:0] i_mag, i_norm, i2f_y;
  logic [5:0]  i_lz;
  logic [24:0] i_m25;
  logic [7:0]  i_exp;
  logic [7:0]  f_exp;               // F2I
  logic [31:0] f_mag, f2i_y;

  always_comb begin
    ac        = fp_is_zero(a) ? {a[31], 31'd0} : a;
    bc        = fp_is_zero(b) ? {b[31], 31'd0} : b;
    a_nan     = fp_is_nan(a);
    b_nan     = fp_is_nan(b);
    both_zero = fp_is_zero(a) && fp_is_zero(b);
    // order of sign-magnitude numbers; -0 counts as below +0 (min/max only)
    if (ac[31] != bc[31]) a_lt_b = ac[31];
    else if (ac[31])      a_lt_b = ac[30:0] > bc[30:0];
    else                  a_lt_b = ac[30:0] < bc[30:0];

    // ---- I2F: signed int32 -> FP32, round to nearest even ----
    i_neg  = a[31];
    i_mag  = i_neg ? (~a + 32'd1) : a;          // |a|; 0x80000000 stays 0x80000000 = 2^31
    i_lz   = lzc32(i_mag);
    i_norm = i_mag << i_lz;                     // leading 1 at bit 31
    i_m25  = {1'b0, i_norm[31:8]} + 25'(i_norm[7] && ((|i_norm[6:0]) || i_norm[8]));
    i_exp  = 8'(158 - int'(i_lz));              // 127 + 31 - lz
    if (a == 32'd0)     i2f_y = 32'd0;
    else if (i_m25[24]) i2f_y = {i_neg, i_exp + 8'd1, i_m25[23:1]};
    else                i2f_y = {i_neg, i_exp, i_m25[22:0]};

    // ---- F2I: FP32 -> int32, truncate toward zero, saturate, NaN -> 0 ----
    f_exp = a[30:23];
    f_mag = {1'b1, a[22:0], 8'd0} >> (8'd158 - f_exp);   // used only for 127 <= exp <= 157
    if (a_nan)                f2i_y = 32'd0;
    else if (f_exp < 8'd127)  f2i_y = 32'd0;                               // |a| < 1, zero, denormal
    else if (f_exp >= 8'd158) f2i_y = a[31] ? 32'h8000_0000 : 32'h7FFF_FFFF; // |a| >= 2^31, inf
    else                      f2i_y = a[31] ? (~f_mag + 32'd1) : f_mag;

    case (op)
      OP_FSLT: y = {31'd0, !a_nan && !b_nan && !both_zero && a_lt_b};
      OP_FSEQ: y = {31'd0, !a_nan && !b_nan && (both_zero || ac == bc)};
      OP_FMIN: y = (a_nan && b_nan) ? FP_NAN : a_nan ? bc : b_nan ? ac : (a_lt_b ? ac : bc);
      OP_FMAX: y = (a_nan && b_nan) ? FP_NAN : a_nan ? bc : b_nan ? ac : (a_lt_b ? bc : ac);
      OP_I2F:  y = i2f_y;
      OP_F2I:  y = f2i_y;
      default: y = 32'd0;
    endcase
  end
endmodule
```

### The 8-lane FPU

`ember_fpu` instantiates eight FMA lanes and eight misc lanes. All FP instructions have the same four-cycle latency, so the misc results (ready after one combinational step) are simply delayed by four registers beside the FMA pipeline. The control information (warp, destination register, mask) travels along in the same way, so the FPU needs no handshake: its result slot was booked when the instruction issued.

```systemverilog
// ember_fpu.sv: 8-lane FP32 unit. Every FP opcode has the same 4-cycle latency.
module ember_fpu
  import ember_pkg::*;
(
  input  logic             clk,
  input  logic             rst_n,
  input  logic             in_valid,
  input  opcode_t          in_op,
  input  vec_t             in_a,
  input  vec_t             in_b,
  input  vec_t             in_c,
  input  logic [WID_W-1:0] in_wid,
  input  logic [REG_W-1:0] in_rd,
  input  mask_t            in_mask,
  output logic             out_valid,   // 4 cycles after in_valid
  output vec_t             out_y,
  output logic [WID_W-1:0] out_wid,
  output logic [REG_W-1:0] out_rd,
  output mask_t            out_mask,
  output logic             busy         // some stage is occupied
);
  localparam int STAGES = 4;

  logic in_is_fma;
  vec_t fma_y, misc_y;

  assign in_is_fma = (in_op == OP_FADD) || (in_op == OP_FSUB) ||
                     (in_op == OP_FMUL) || (in_op == OP_FFMA);

  for (genvar l = 0; l < WARP_SIZE; l++) begin : g_lane
    ember_fp_fma  u_fma  (.clk(clk), .op(in_op), .a(in_a[l]), .b(in_b[l]), .c(in_c[l]), .y(fma_y[l]));
    ember_fp_misc u_misc (.op(in_op), .a(in_a[l]), .b(in_b[l]), .y(misc_y[l]));
  end

  // control (and the one-step misc results) travel beside the FMA pipeline, one register per stage
  logic [STAGES-1:0]                v, is_fma;
  logic [STAGES-1:0][WID_W-1:0]     wid;
  logic [STAGES-1:0][REG_W-1:0]     rd;
  logic [STAGES-1:0][WARP_SIZE-1:0] msk;
  vec_t [STAGES-1:0]                misc_d;

  always_ff @(posedge clk) begin
    if (!rst_n) v <= '0;
    else        v <= {v[STAGES-2:0], in_valid};
  end

  always_ff @(posedge clk) begin
    is_fma <= {is_fma[STAGES-2:0], in_is_fma};
    wid    <= {wid[STAGES-2:0], in_wid};
    rd     <= {rd[STAGES-2:0], in_rd};
    msk    <= {msk[STAGES-2:0], in_mask};
    misc_d <= {misc_d[STAGES-2:0], misc_y};
  end

  assign out_valid = v[STAGES-1];
  assign out_y     = is_fma[STAGES-1] ? fma_y : misc_d[STAGES-1];
  assign out_wid   = wid[STAGES-1];
  assign out_rd    = rd[STAGES-1];
  assign out_mask  = msk[STAGES-1];
  assign busy      = |v;
endmodule
```

### How the FP datapath was checked

Floating-point RTL is easy to get almost right. Before writing `ember_fp_fma`, we wrote a bit-accurate Python model of the same algorithm (same widths, same stages, same sticky handling) and compared it against exact rational arithmetic (Python's `fractions.Fraction`) followed by an RNE-and-FTZ rounding step. The comparison covered 200,000 operands: random bit patterns, values near powers of two, near overflow and underflow, and additions that cancel almost completely. It found no mismatch. The same was done for the misc operations (300,000 cases, no mismatch). This checks the *algorithm*; Chapter 32 checks that the RTL implements it, by comparing the RTL against the reference simulator.

## 28.9 The branch unit and the SIMT stack

The branch unit executes `JMP`, `BZ`, `BNZ`, `SSY` and `SYNC` in the X stage. Each warp has its own stack of 16 entries. An entry holds a kind (SYNC or DIV), a PC and a mask. The rules are those of Chapter 27, Section 27.8:

- `SSY L` pushes {SYNC, L, active mask}.
- `BZ`/`BNZ rs1, L`: let T be the active lanes where the branch is taken and N the other active lanes. If N is empty, jump (uniform taken). If T is empty, fall through. Otherwise push {DIV, PC+4, N}, continue with active = T at L.
- `SYNC` pops the top entry and continues there with its mask. With an empty stack it is an error (ERROR 2).
- A push onto a full stack (the 17th entry) is ERROR 1.

![Figure 28.4: SIMT stack during an if/else](images/ch28-simt-stack.svg)

*Figure 28.4: One warp running an if/else. `SSY` pushes the join point; the divergent `BZ` pushes the not-taken lanes and runs the taken lanes (0, 2, 4, 6) first; the first `SYNC` pops the DIV entry and runs the other lanes; the second `SYNC` pops the SYNC entry and all lanes continue at the join point.*

```systemverilog
// ember_simt_stack.sv: branch unit. Per-warp SIMT stacks and the divergence rules of Chapter 27.
module ember_simt_stack
  import ember_pkg::*;
(
  input  logic                 clk,
  input  logic                 rst_n,
  input  logic                 clear,        // new workgroup: every stack empty
  // one control-flow instruction per cycle, from the X stage
  input  logic                 valid,
  input  opcode_t              op,           // OP_JMP, OP_BZ, OP_BNZ, OP_SSY or OP_SYNC
  input  logic [WID_W-1:0]     wid,
  input  logic [31:0]          pc,           // address of this instruction
  input  logic [31:0]          target,       // PC + 4 + (sext(imm) << 2)
  input  mask_t                active,       // the warp's active mask
  input  mask_t                cond_nz,      // per lane: rs1 != 0
  // results (combinational; the core applies them at the end of the cycle)
  output logic [31:0]          next_pc,
  output mask_t                next_active,
  output logic                 overflow,     // push onto a full stack: ERROR 1
  output logic                 underflow,    // SYNC with an empty stack: ERROR 2
  output logic [NUM_WARPS-1:0] empty         // per warp: stack empty (checked by EXIT)
);
  localparam int   SP_W  = $clog2(SIMT_DEPTH + 1);   // 0..16 entries: 5 bits
  localparam int   IDX_W = $clog2(SIMT_DEPTH);       // 4
  localparam logic KIND_SYNC = 1'b0, KIND_DIV = 1'b1;

  // NUM_WARPS stacks of SIMT_DEPTH entries {kind, pc, mask}
  logic [31:0]     stk_pc   [NUM_WARPS][SIMT_DEPTH];
  mask_t           stk_mask [NUM_WARPS][SIMT_DEPTH];
  logic            stk_kind [NUM_WARPS][SIMT_DEPTH];  // kept for debug; SYNC pops either kind
  logic [SP_W-1:0] sp       [NUM_WARPS];              // entries in use

  logic [SP_W-1:0]  cur_sp;
  logic [IDX_W-1:0] top;
  mask_t            taken, not_taken;
  logic             push, pop, push_kind, sync_empty;
  logic [31:0]      push_pc;
  mask_t            push_mask;

  assign cur_sp = sp[wid];
  assign top    = IDX_W'(cur_sp - 1'b1);

  always_comb begin
    // T = active lanes whose condition holds, N = the other active lanes
    taken     = (op == OP_BZ) ? (active & ~cond_nz) : (active & cond_nz);
    not_taken = active & ~taken;

    next_pc     = pc + 32'd4;
    next_active = active;
    push        = 1'b0;
    pop         = 1'b0;
    push_kind   = KIND_SYNC;
    push_pc     = '0;
    push_mask   = '0;
    sync_empty  = 1'b0;

    case (op)
      OP_JMP: next_pc = target;                        // JMP is always uniform
      OP_BZ, OP_BNZ: begin
        if (not_taken == '0) begin                     // N = 0: uniform taken
          next_pc = target;
        end else if (taken == '0) begin                // T = 0: uniform not taken
          next_pc = pc + 32'd4;
        end else begin                                 // divergent
          push        = 1'b1;
          push_kind   = KIND_DIV;
          push_pc     = pc + 32'd4;                    // N resumes at the fall-through
          push_mask   = not_taken;
          next_active = taken;                         // T runs first, at the target
          next_pc     = target;
        end
      end
      OP_SSY: begin                                    // remember where everyone meets again
        push      = 1'b1;
        push_kind = KIND_SYNC;
        push_pc   = target;
        push_mask = active;
      end
      OP_SYNC: begin                                   // pop: whatever is on top runs next
        if (cur_sp == '0) begin
          sync_empty = 1'b1;
        end else begin
          pop         = 1'b1;
          next_pc     = stk_pc[wid][top];
          next_active = stk_mask[wid][top];
        end
      end
      default: ;
    endcase
  end

  assign overflow  = valid && push && (cur_sp == SP_W'(SIMT_DEPTH));
  assign underflow = valid && sync_empty;

  // stack pointers
  always_ff @(posedge clk) begin
    if (!rst_n || clear) begin
      for (int w = 0; w < NUM_WARPS; w++) sp[w] <= '0;
    end else if (valid) begin
      if (push && !overflow) sp[wid] <= cur_sp + 1'b1;
      else if (pop)          sp[wid] <= cur_sp - 1'b1;
    end
  end

  // entries (no reset: an entry is read only after it has been pushed)
  always_ff @(posedge clk) begin
    if (valid && push && !overflow) begin
      stk_pc  [wid][cur_sp[IDX_W-1:0]] <= push_pc;
      stk_mask[wid][cur_sp[IDX_W-1:0]] <= push_mask;
      stk_kind[wid][cur_sp[IDX_W-1:0]] <= push_kind;
    end
  end

  always_comb begin
    for (int w = 0; w < NUM_WARPS; w++) empty[w] = (sp[w] == '0);
  end
endmodule
```

The module splits naturally into two parts. A combinational block computes T and N, the next PC, the next mask, and whether to push or pop. Two sequential blocks update the stack pointer and write the pushed entry. The stack entries themselves have no reset: an entry is only read after it has been pushed, and the stack pointers (which are reset) decide what is valid. Leaving the 8 × 16 × 41 bits without reset allows synthesis to map them to distributed (LUT) RAM instead of flip-flops.

The core computes the branch target before calling the unit: `target = PC + 4 + (imm << 2)`, with `imm` already sign-extended (26 bits for `JMP`, 16 for the others). The `cond_nz` input is simply `rs1 != 0` for each lane.

## 28.10 Barriers, EXIT and errors

These are the last pieces of control logic, and they live in `ember_core` because they involve several warps at once.

**Barrier.** When `BAR` reaches X with all lanes active, the warp's `warp_at_bar` bit is set, and the scheduler stops issuing that warp. When every warp that is still running has arrived, all `warp_at_bar` bits are cleared in one cycle and the warps continue. Warps that have already exited count as arrived, so a workgroup in which some warps finish early does not deadlock (this is our reading of Chapter 27, and the reference simulator does the same).

**EXIT.** `EXIT` with all lanes active and an empty SIMT stack clears the warp's `warp_running` bit. When no warp is running and the pipeline is empty, the core reports the workgroup as done.

**Errors.** Table 28.4 lists what the core detects and where. Chapter 27 leaves the behavior of `BAR` and `EXIT` in a diverged warp undefined; the RTL reports them as illegal instructions, which is what a careful reference simulator does too.

| Condition | Detected in | ERROR_CODE |
|---|---|---|
| a 17th SIMT stack entry (`SSY` or divergent `BZ`/`BNZ`) | branch unit, X | 1 |
| opcode not in the ISA, or `S2R` with an unknown number | X (decoded as `illegal`) | 2 |
| `SYNC` with an empty stack | branch unit, X | 2 |
| `BAR` with some lanes inactive | X | 2 |
| `EXIT` with some lanes inactive or a non-empty stack | X | 2 |
| an active lane accesses a non-multiple-of-4 address | LSU (Chapter 29) | 3 |
| bad launch configuration | host interface (Chapter 30) | 4 |

*Table 28.4: Errors detected by the core and elsewhere.*

The first error wins: it is latched with its code, and later ones are ignored. After an error the core stops fetching and issuing, lets the instructions already in the pipeline finish (so no memory transaction is cut in half), and then reports `wg_done` with `error = 1`. Stopping cleanly is simpler and safer than stopping instantly, and Chapter 27 makes no promise about how far other warps get.

## 28.11 Wiring the core together

`ember_core` holds the state that does not belong to any one unit, the warp table, and connects the modules. It is the longest file of the design, so we show it in parts, in file order. Together the parts are the complete module.

The warp table has one entry per warp slot: running, waiting for a control instruction, waiting at a barrier, next PC, active mask and the instruction buffer. The F and D stages are the fetch unit, the I-cache and the decoder.

```systemverilog
// ember_core.sv: one Ember compute core. 8 warps x 8 lanes, pipeline F D I R X W.
module ember_core
  import ember_pkg::*;
#(
  parameter int CORE_ID = 0
)(
  input  logic                  clk,
  input  logic                  rst_n,
  // ---------------- dispatcher (Chapter 30) ----------------
  input  logic                  kernel_start,   // pulse at START: invalidate L1s, clear the error
  input  logic                  launch,         // pulse: run workgroup launch_wgid (only when idle)
  input  logic [31:0]           launch_wgid,
  input  logic [31:0]           kernel_pc,
  input  logic [31:0]           args_ptr,
  input  logic [31:0]           num_wg,
  input  logic [6:0]            wg_size,        // threads per workgroup: 8..64
  output logic                  idle,           // no workgroup resident
  output logic                  wg_done,        // pulse: workgroup finished (or stopped by an error)
  output logic                  error,          // an error stopped this core; valid with wg_done
  output err_t                  error_code,
  // ---------------- instruction memory port (ember_mem_arbiter) ----------------
  output logic                  imem_req_valid,
  input  logic                  imem_req_ready,
  output logic [31:0]           imem_req_addr,
  input  logic                  imem_resp_valid,
  input  logic [LINE_BITS-1:0]  imem_resp_rdata,
  // ---------------- data memory port (ember_mem_arbiter) ----------------
  output logic                  dmem_req_valid,
  input  logic                  dmem_req_ready,
  output mem_cmd_t              dmem_req_cmd,
  output logic [31:0]           dmem_req_addr,
  output logic [LINE_BITS-1:0]  dmem_req_wdata,
  output logic [LINE_BYTES-1:0] dmem_req_wstrb,
  input  logic                  dmem_resp_valid,
  input  logic [LINE_BITS-1:0]  dmem_resp_rdata
);
  // =================================================================================
  // Warp table and core state
  // =================================================================================
  logic [NUM_WARPS-1:0]       warp_running;    // resident and not yet exited
  logic [NUM_WARPS-1:0]       warp_wait_ctrl;  // control instruction in flight: next PC unknown
  logic [NUM_WARPS-1:0]       warp_at_bar;     // waiting at BAR
  logic [NUM_WARPS-1:0][31:0] warp_pc;         // address of the next instruction to fetch
  mask_t [NUM_WARPS-1:0]      warp_mask;       // active mask
  logic [NUM_WARPS-1:0]       ib_valid;        // one-entry instruction buffer per warp
  decoded_t [NUM_WARPS-1:0]   ib_inst;
  logic [NUM_WARPS-1:0][31:0] ib_pc;

  logic        active;                         // a workgroup is resident
  logic [31:0] wgid_q;
  logic [6:0]  wg_size_q;
  logic        err_q;
  err_t        err_code_q;
  logic [31:0] clock_q;                        // %clock

  // =================================================================================
  // F and D: fetch, I-cache, decode
  // =================================================================================
  logic [NUM_WARPS-1:0] fetch_eligible;
  logic                 ic_req_valid, ic_req_ready, ic_resp_valid, ic_idle;
  logic [31:0]          ic_req_addr, ic_resp_inst;
  logic                 f_valid, fetch_busy;
  logic [WID_W-1:0]     f_wid;
  logic [31:0]          f_pc, f_inst;
  decoded_t             f_dec;

  // no speculation: a warp with a control instruction in flight does not fetch
  assign fetch_eligible = warp_running & ~ib_valid & ~warp_wait_ctrl & {NUM_WARPS{active && !err_q}};

  ember_fetch u_fetch (
    .clk, .rst_n,
    .eligible      (fetch_eligible),
    .pc            (warp_pc),
    .ic_req_valid, .ic_req_ready, .ic_req_addr, .ic_resp_valid, .ic_resp_inst,
    .out_valid     (f_valid),
    .out_wid       (f_wid),
    .out_pc        (f_pc),
    .out_inst      (f_inst),
    .busy          (fetch_busy)
  );

  ember_icache u_icache (
    .clk, .rst_n,
    .invalidate     (kernel_start),
    .req_valid      (ic_req_valid),
    .req_ready      (ic_req_ready),
    .req_addr       (ic_req_addr),
    .resp_valid     (ic_resp_valid),
    .resp_inst      (ic_resp_inst),
    .mem_req_valid  (imem_req_valid),
    .mem_req_ready  (imem_req_ready),
    .mem_req_addr   (imem_req_addr),
    .mem_resp_valid (imem_resp_valid),
    .mem_resp_rdata (imem_resp_rdata),
    .idle           (ic_idle)
  );

  ember_decode u_decode (.inst(f_inst), .d(f_dec));

```

Next come the pipeline registers, the I stage (scoreboard and scheduler) and the register file. The LSU counts as busy from the moment an LSU instruction issues, so that a second one cannot issue while the first is still in R or X.

```systemverilog
  // =================================================================================
  // Pipeline registers (declared here because the scheduler looks at R and X)
  // =================================================================================
  logic             r_valid, x_valid, w_valid;
  decoded_t         r_inst, x_inst;
  logic [WID_W-1:0] r_wid, x_wid, w_wid;
  logic [31:0]      r_pc, x_pc;
  mask_t            r_mask, x_mask, w_mask;
  vec_t             x_a, x_b, x_c, w_data;
  logic [REG_W-1:0] w_rd;

  // register-file write port (W stage)
  logic             rf_we;
  logic [WID_W-1:0] rf_wwid;
  logic [REG_W-1:0] rf_wreg;
  mask_t            rf_wmask;
  vec_t             rf_wdata;

  // =================================================================================
  // I: scoreboard and scheduler
  // =================================================================================
  logic [NUM_WARPS-1:0][NUM_REGS-1:0] sb_pending;
  logic             issue_valid;
  logic [WID_W-1:0] issue_wid;
  decoded_t         iss;
  logic             lsu_busy, lsu_busy_all, lsu_wb_valid, lsu_wb_ready;

  assign iss = ib_inst[issue_wid];
  // the LSU counts as busy from the moment an LSU instruction issues
  assign lsu_busy_all = lsu_busy || (r_valid && r_inst.unit == UNIT_LSU) ||
                                    (x_valid && x_inst.unit == UNIT_LSU);

  ember_scoreboard u_sb (
    .clk, .rst_n,
    .clear     (launch),
    .set_valid (issue_valid && iss.we),
    .set_wid   (issue_wid),
    .set_reg   (iss.rd),
    .clr_valid (rf_we),
    .clr_wid   (rf_wwid),
    .clr_reg   (rf_wreg),
    .pending   (sb_pending)
  );

  ember_scheduler u_sched (
    .clk, .rst_n,
    .halt        (!active || err_q),
    .ib_valid    (ib_valid),
    .ib_inst     (ib_inst),
    .blocked     (warp_at_bar | ~warp_running),
    .pending     (sb_pending),
    .lsu_busy    (lsu_busy_all),
    .lsu_wb_wait (lsu_wb_valid),
    .issue_valid (issue_valid),
    .issue_wid   (issue_wid)
  );

  // =================================================================================
  // R: register file (read addresses come from the I stage)
  // =================================================================================
  vec_t rf_rdata1, rf_rdata2, rf_rdata3;

  ember_regfile u_rf (
    .clk,
    .rd_wid  (issue_wid),
    .rs1     (iss.rs1),
    .rs2     (iss.rs2),
    .rs3     (iss.rs3),
    .rdata1  (rf_rdata1),
    .rdata2  (rf_rdata2),
    .rdata3  (rf_rdata3),
    .we      (rf_we),
    .wr_wid  (rf_wwid),
    .wr_reg  (rf_wreg),
    .wr_mask (rf_wmask),
    .wr_data (rf_wdata)
  );

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      r_valid <= 1'b0;
      x_valid <= 1'b0;
    end else begin
      r_valid <= issue_valid;
      x_valid <= r_valid;
    end
  end

  always_ff @(posedge clk) begin
    // I -> R
    r_inst <= iss;
    r_wid  <= issue_wid;
    r_pc   <= ib_pc[issue_wid];
    r_mask <= warp_mask[issue_wid];
    // R -> X: operands leave the register file during R
    x_inst <= r_inst;
    x_wid  <= r_wid;
    x_pc   <= r_pc;
    x_mask <= r_mask;
    x_a    <= rf_rdata1;
    x_b    <= rf_rdata2;
    x_c    <= rf_rdata3;
  end

```

The X stage: eight ALUs, the `S2R` multiplexer and the FPU. `S2R` computes `%tid` as warp slot × 8 + lane, which is the thread's index in the workgroup because warp slot *w* holds threads 8*w* to 8*w*+7.

```systemverilog
  // =================================================================================
  // X: ALU and S2R (1 cycle), FPU (4 cycles), LSU (variable), branch unit
  // =================================================================================
  vec_t alu_y, sr_y, x_result;

  for (genvar l = 0; l < WARP_SIZE; l++) begin : g_alu
    ember_alu u_alu (.op(x_inst.op), .a(x_a[l]), .b(x_b[l]), .c(x_c[l]), .imm(x_inst.imm), .y(alu_y[l]));
  end

  always_comb begin
    for (int l = 0; l < WARP_SIZE; l++) begin
      case (x_inst.imm[15:0])
        SR_TID:   sr_y[l] = 32'(x_wid) * 32'(WARP_SIZE) + 32'(l);   // warp slot = warp in workgroup
        SR_NTID:  sr_y[l] = 32'(wg_size_q);
        SR_WGID:  sr_y[l] = wgid_q;
        SR_NWG:   sr_y[l] = num_wg;
        SR_LANE:  sr_y[l] = 32'(l);
        SR_WARP:  sr_y[l] = 32'(x_wid);
        SR_CORE:  sr_y[l] = 32'(CORE_ID);
        SR_ARGS:  sr_y[l] = args_ptr;
        SR_CLOCK: sr_y[l] = clock_q;
        default:  sr_y[l] = 32'd0;
      endcase
    end
  end
  assign x_result = (x_inst.op == OP_S2R) ? sr_y : alu_y;

  // ALU-class results go to W one cycle later (their slot was reserved at issue)
  always_ff @(posedge clk) begin
    if (!rst_n) w_valid <= 1'b0;
    else        w_valid <= x_valid && x_inst.unit == UNIT_ALU && x_inst.we;
  end
  always_ff @(posedge clk) begin
    w_wid  <= x_wid;
    w_rd   <= x_inst.rd;
    w_mask <= x_mask;
    w_data <= x_result;
  end

  // ---------------- FPU ----------------
  logic             fpu_valid, fpu_busy;
  vec_t             fpu_y;
  logic [WID_W-1:0] fpu_wid;
  logic [REG_W-1:0] fpu_rd;
  mask_t            fpu_mask;

  ember_fpu u_fpu (
    .clk, .rst_n,
    .in_valid  (x_valid && x_inst.unit == UNIT_FPU && x_inst.we),  // a result for r0 is dropped
    .in_op     (x_inst.op),
    .in_a      (x_a),
    .in_b      (x_b),
    .in_c      (x_c),
    .in_wid    (x_wid),
    .in_rd     (x_inst.rd),
    .in_mask   (x_mask),
    .out_valid (fpu_valid),
    .out_y     (fpu_y),
    .out_wid   (fpu_wid),
    .out_rd    (fpu_rd),
    .out_mask  (fpu_mask),
    .busy      (fpu_busy)
  );

```

The LSU, shared memory and L1 data cache are instantiated here; Chapter 29 explains them.

```systemverilog
  // ---------------- LSU, shared memory, L1 data cache (Chapter 29) ----------------
  logic                  lsu_misaligned;
  logic [WID_W-1:0]      lsu_wb_wid;
  logic [REG_W-1:0]      lsu_wb_rd;
  mask_t                 lsu_wb_mask;
  vec_t                  lsu_wb_data;
  logic                  sm_req_valid, sm_req_ready, sm_req_write, sm_resp_valid;
  mask_t                 sm_req_mask;
  vec_t                  sm_req_addr, sm_req_wdata, sm_resp_rdata;
  logic                  dc_req_valid, dc_req_ready, dc_resp_valid, dc_idle;
  mem_cmd_t              dc_req_cmd;
  logic [31:0]           dc_req_addr;
  logic [LINE_BITS-1:0]  dc_req_wdata, dc_resp_rdata;
  logic [LINE_BYTES-1:0] dc_req_wstrb;

  ember_lsu u_lsu (
    .clk, .rst_n,
    .in_valid   (x_valid && x_inst.unit == UNIT_LSU),
    .in_op      (x_inst.op),
    .in_wid     (x_wid),
    .in_rd      (x_inst.rd),
    .in_we      (x_inst.we),
    .in_mask    (x_mask),
    .in_base    (x_a),
    .in_data    (x_b),
    .in_imm     (x_inst.imm),
    .busy       (lsu_busy),
    .misaligned (lsu_misaligned),
    .wb_valid   (lsu_wb_valid),
    .wb_ready   (lsu_wb_ready),
    .wb_wid     (lsu_wb_wid),
    .wb_rd      (lsu_wb_rd),
    .wb_mask    (lsu_wb_mask),
    .wb_data    (lsu_wb_data),
    .sm_req_valid, .sm_req_ready, .sm_req_write, .sm_req_mask, .sm_req_addr, .sm_req_wdata,
    .sm_resp_valid, .sm_resp_rdata,
    .dc_req_valid, .dc_req_ready, .dc_req_cmd, .dc_req_addr, .dc_req_wdata, .dc_req_wstrb,
    .dc_resp_valid, .dc_resp_rdata
  );

  ember_shared_mem u_smem (
    .clk, .rst_n,
    .req_valid  (sm_req_valid),
    .req_ready  (sm_req_ready),
    .req_write  (sm_req_write),
    .req_mask   (sm_req_mask),
    .req_addr   (sm_req_addr),
    .req_wdata  (sm_req_wdata),
    .resp_valid (sm_resp_valid),
    .resp_rdata (sm_resp_rdata)
  );

  ember_dcache u_dcache (
    .clk, .rst_n,
    .invalidate     (kernel_start),
    .req_valid      (dc_req_valid),
    .req_ready      (dc_req_ready),
    .req_cmd        (dc_req_cmd),
    .req_addr       (dc_req_addr),
    .req_wdata      (dc_req_wdata),
    .req_wstrb      (dc_req_wstrb),
    .resp_valid     (dc_resp_valid),
    .resp_rdata     (dc_resp_rdata),
    .mem_req_valid  (dmem_req_valid),
    .mem_req_ready  (dmem_req_ready),
    .mem_req_cmd    (dmem_req_cmd),
    .mem_req_addr   (dmem_req_addr),
    .mem_req_wdata  (dmem_req_wdata),
    .mem_req_wstrb  (dmem_req_wstrb),
    .mem_resp_valid (dmem_resp_valid),
    .mem_resp_rdata (dmem_resp_rdata),
    .idle           (dc_idle)
  );

```

The branch unit and the W stage. ALU results have priority over FPU results only in principle: the reservation guarantees that they never want the same cycle. The LSU writes when neither does.

```systemverilog
  // ---------------- branch unit and SIMT stack ----------------
  logic                 ctrl_fire, stk_valid, stk_overflow, stk_underflow;
  mask_t                x_nz, stk_next_mask;
  logic [31:0]          x_target, stk_next_pc;
  logic [NUM_WARPS-1:0] stk_empty;

  assign ctrl_fire = x_valid && x_inst.unit == UNIT_CTRL;
  assign stk_valid = ctrl_fire && !x_inst.illegal &&
                     (x_inst.op == OP_JMP || x_inst.op == OP_BZ || x_inst.op == OP_BNZ ||
                      x_inst.op == OP_SSY || x_inst.op == OP_SYNC);
  assign x_target  = x_pc + 32'd4 + (x_inst.imm << 2);

  always_comb begin
    for (int l = 0; l < WARP_SIZE; l++) x_nz[l] = (x_a[l] != 32'd0);
  end

  ember_simt_stack u_simt (
    .clk, .rst_n,
    .clear       (launch),
    .valid       (stk_valid),
    .op          (x_inst.op),
    .wid         (x_wid),
    .pc          (x_pc),
    .target      (x_target),
    .active      (x_mask),
    .cond_nz     (x_nz),
    .next_pc     (stk_next_pc),
    .next_active (stk_next_mask),
    .overflow    (stk_overflow),
    .underflow   (stk_underflow),
    .empty       (stk_empty)
  );

  // =================================================================================
  // W: one write per cycle. ALU and FPU own reserved slots; the LSU takes free ones.
  // =================================================================================
  always_comb begin
    lsu_wb_ready = 1'b0;
    rf_we        = 1'b0;
    rf_wwid      = w_wid;
    rf_wreg      = w_rd;
    rf_wmask     = w_mask;
    rf_wdata     = w_data;
    if (w_valid) begin
      rf_we = 1'b1;
    end else if (fpu_valid) begin
      rf_we    = 1'b1;
      rf_wwid  = fpu_wid;
      rf_wreg  = fpu_rd;
      rf_wmask = fpu_mask;
      rf_wdata = fpu_y;
    end else if (lsu_wb_valid) begin
      rf_we        = 1'b1;
      lsu_wb_ready = 1'b1;
      rf_wwid      = lsu_wb_wid;
      rf_wreg      = lsu_wb_rd;
      rf_wmask     = lsu_wb_mask;
      rf_wdata     = lsu_wb_data;
    end
  end

```

Finally, error detection, the warp table updates (D fills a buffer, I empties it, X resolves control instructions), the barrier, and the workgroup life cycle. A `launch` pulse from the dispatcher starts WG_SIZE/8 warps at KERNEL_PC with all lanes active; scoreboard and SIMT stacks are cleared by the same pulse.

```systemverilog
  // =================================================================================
  // Errors (the first one wins; the core then stops issuing and drains)
  // =================================================================================
  logic err_now;
  err_t err_now_code;

  always_comb begin
    err_now      = 1'b0;
    err_now_code = ERR_NONE;
    if (ctrl_fire) begin
      if (x_inst.illegal) begin
        err_now = 1'b1; err_now_code = ERR_ILLEGAL;      // opcode not in the ISA
      end else if (stk_overflow) begin
        err_now = 1'b1; err_now_code = ERR_STACK;        // 17th SIMT stack entry
      end else if (stk_underflow) begin
        err_now = 1'b1; err_now_code = ERR_ILLEGAL;      // SYNC with an empty stack
      end else if (x_inst.op == OP_BAR && x_mask != '1) begin
        err_now = 1'b1; err_now_code = ERR_ILLEGAL;      // BAR while diverged
      end else if (x_inst.op == OP_EXIT && (x_mask != '1 || !stk_empty[x_wid])) begin
        err_now = 1'b1; err_now_code = ERR_ILLEGAL;      // EXIT while diverged
      end
    end
    if (!err_now && lsu_misaligned) begin
      err_now = 1'b1; err_now_code = ERR_ALIGN;          // word access not 4-byte aligned
    end
  end

  // =================================================================================
  // Warp table updates, barrier, workgroup completion
  // =================================================================================
  logic bar_release, pipe_empty, finish;

  // every warp that is still running has arrived (exited warps count as arrived)
  assign bar_release = active && (warp_at_bar != '0) && ((warp_running & ~warp_at_bar) == '0);
  assign pipe_empty  = !issue_valid && !r_valid && !x_valid && !w_valid &&
                       !fpu_busy && !lsu_busy && !fetch_busy && ic_idle && dc_idle;
  assign finish      = active && pipe_empty && ((warp_running == '0) || err_q);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      warp_running   <= '0;
      warp_wait_ctrl <= '0;
      warp_at_bar    <= '0;
      ib_valid       <= '0;
    end else if (launch) begin
      // WG_SIZE/8 warps start at KERNEL_PC, all lanes active, stacks empty
      for (int w = 0; w < NUM_WARPS; w++) begin
        warp_running[w] <= (w < int'(wg_size[6:3]));
        warp_pc[w]      <= kernel_pc;
        warp_mask[w]    <= '1;
      end
      warp_wait_ctrl <= '0;
      warp_at_bar    <= '0;
      ib_valid       <= '0;
    end else begin
      // D: the fetched instruction lands in its warp's buffer; the warp's PC moves on
      if (f_valid) begin
        ib_valid[f_wid] <= 1'b1;
        ib_inst[f_wid]  <= f_dec;
        ib_pc[f_wid]    <= f_pc;
        warp_pc[f_wid]  <= f_pc + 32'd4;
      end
      // I: the issued instruction leaves the buffer
      if (issue_valid) begin
        ib_valid[issue_wid] <= 1'b0;
        if (iss.unit == UNIT_CTRL) warp_wait_ctrl[issue_wid] <= 1'b1;
      end
      // X: a control instruction resolves; fetching may resume
      if (ctrl_fire) begin
        warp_wait_ctrl[x_wid] <= 1'b0;
        if (stk_valid) begin
          warp_pc[x_wid]   <= stk_next_pc;
          warp_mask[x_wid] <= stk_next_mask;
        end
        if (x_inst.op == OP_BAR  && !err_now) warp_at_bar[x_wid]  <= 1'b1;
        if (x_inst.op == OP_EXIT && !err_now) warp_running[x_wid] <= 1'b0;
      end
      if (bar_release) warp_at_bar  <= '0;
      if (finish)      warp_running <= '0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      active     <= 1'b0;
      wg_done    <= 1'b0;
      err_q      <= 1'b0;
      err_code_q <= ERR_NONE;
      clock_q    <= '0;
    end else begin
      clock_q <= clock_q + 32'd1;
      wg_done <= 1'b0;
      if (kernel_start) begin
        err_q      <= 1'b0;
        err_code_q <= ERR_NONE;
      end
      if (launch) begin
        active    <= 1'b1;
        wgid_q    <= launch_wgid;
        wg_size_q <= wg_size;
      end else if (finish) begin
        active  <= 1'b0;
        wg_done <= 1'b1;
      end
      if (err_now && !err_q) begin
        err_q      <= 1'b1;
        err_code_q <= err_now_code;
      end
    end
  end

  assign idle       = !active;
  assign error      = err_q;
  assign error_code = err_code_q;
endmodule
```

The `finish` condition waits for the whole core to be quiet: nothing in I, R, X or W, the FPU and LSU empty, no fetch in flight and both caches idle. Only then is it safe to start the next workgroup, which reuses the same warp slots, registers and caches.

## 28.12 One warp, cycle by cycle

It helps to follow a single warp through the pipeline. Take the first instructions of `vadd` with all I-cache hits and only this warp running:

| Cycle | Event |
|---|---|
| 0 | F: fetch `S2R r1, %wgid` |
| 1 | D: decoded into the buffer; PC advances |
| 2 | I: issued, write slot in cycle 5 booked; the buffer empties at the end of the cycle |
| 3 | R: register read (`S2R` reads nothing it needs); F of `S2R r2`, now that the buffer is empty |
| 4 | X: `%wgid` selected; D of `S2R r2` |
| 5 | W: r1 written, scoreboard bit cleared; I of `S2R r2` |
| … | the third `S2R` issues in cycle 8; `MAD r4, r1, r2, r3` is fetched in cycle 9 but waits for r3, which is written in cycle 11, and issues in cycle 12 |

*Table 28.5: A lone warp. Fetch and issue alternate because each warp has a one-entry buffer, so one warp issues at best one instruction every three cycles, and a dependent ALU instruction issues four cycles after its producer.*

A single warp therefore uses only a third of the issue slots, and dependent instructions waste more. This is exactly why the core holds eight warps: with eight warps in the round-robin, there is almost always some buffer full and some instruction ready, and the core approaches one issue per cycle. Chapter 6 explains the principle ([Latency Hiding and Scheduling](06-latency-hiding-and-scheduling.md)); here you can see it in the RTL.

## 28.13 How big and how fast?

These are estimates for the Artix-7 XC7A100T (63,400 LUTs, 126,800 flip-flops, 135 block RAMs of 36 Kbit, 240 DSP slices). The real numbers come from synthesis in [Chapter 32](32-verification-and-fpga.md).

| Resource | Per core (estimate) | Basis |
|---|---|---|
| Block RAM (register file) | 24 × 18 Kbit | 8 lanes × 3 copies of 256 × 32 |
| DSP slices | about 40 | a 32 × 32 multiply needs about 3 DSP48 slices, a 24 × 24 one about 2; 8 lanes of each |
| LUTs (FPU) | several thousand | alignment and normalization shifters, leading-zero counters, rounding, per lane |
| Flip-flops | a few thousand | pipeline registers (8 lanes × 3 operands × 32 bits each), scoreboard, FPU stages |

*Table 28.6: Rough resource estimates for one core (memory blocks of Chapter 29 not included).*

Four cores need about 160 of the 240 DSP slices, which fits. LUTs are the tight resource: if the FMA lane costs on the order of 800 LUTs, eight lanes and four cores already use about 26,000 LUTs before the ALUs, the LSU and the caches. If the full design does not fit or does not meet 100 MHz, the first knob is `NUM_CORES = 2` in `ember_pkg`; everything else is parameterized.

The likely critical paths at 100 MHz are the single-cycle 32 × 32 `MAD` in the ALU, the alignment shift in FMA stage 2 and the normalization shift in stage 4. Each can be split into two stages if needed, at the cost of a longer writeback slot (`ALU_WB_SLOT` or `FPU_WB_SLOT`) and one more cycle of latency.

## Key Takeaways

- An in-order SIMT core is a small set of modules: fetch, decode, a scoreboard, a scheduler, a register file, a few execution units and a branch unit. Most of the subtlety is in how they agree on timing.
- One instruction buffer entry per warp plus "no fetch while a control instruction is in flight" removes all speculation and all flushing, at the cost of per-warp bubbles that other warps hide.
- A scoreboard that checks sources *and* destination removes every register hazard; a shift register of booked writeback cycles lets fixed-latency units share one write port, and the variable-latency LSU fills the gaps.
- Three replicated block-RAM copies give each lane three read ports and one write port.
- FADD, FSUB, FMUL and FFMA can share one fused multiply-add datapath; RNE needs only a guard bit, a sticky bit and the last kept bit.
- The SIMT stack is a per-warp array plus a stack pointer; `SSY` and divergent branches push, `SYNC` pops.
- Errors are latched (first one wins), the core drains its pipeline, and only then reports the workgroup as finished.

## Check Your Understanding

1. Why must the scoreboard check the destination register of an instruction, not only its sources? Give a concrete instruction pair that would go wrong without the check.

<details>
<summary>Answer</summary>

Because units have different latencies, two writes to the same register could complete out of order. Example: `LDW r4, 0(r5)` followed by `ADD r4, r1, r2` in the same warp. The ADD would write r4 after three cycles and the load, many cycles later, would overwrite it with the older value. Checking the destination makes the ADD wait until the load has written r4.

</details>

2. An FPU instruction issued in cycle 10 and an ALU instruction ready in cycle 13: can the ALU instruction issue in cycle 13? What does `resv` look like?

<details>
<summary>Answer</summary>

No. The FPU result writes in cycle 16. An ALU instruction issued in cycle 13 would write in cycle 13 + 3 = 16. In cycle 13, `resv[3]` is 1 (the FPU booking is three cycles away), so the ALU instruction waits and issues in cycle 14, writing in cycle 17.

</details>

3. Why does the register file need a separate R stage, and why can a dependent instruction never read a stale value even though reads and writes happen in the same RAM?

<details>
<summary>Answer</summary>

Block RAM reads are synchronous: the address goes in one cycle and the data comes out in the next, so the pipeline needs a cycle (R) between presenting the address (I) and using the data (X). A dependent instruction can only issue after its source's scoreboard bit has been cleared, which happens at the end of the W cycle that writes the RAM, so its read always happens after the write.

</details>

4. Compute `FADD 1.0, 2^-24` and `FADD (1 + 2^-23), 2^-24` under round to nearest even. Why do they round in different directions?

<details>
<summary>Answer</summary>

Both exact sums lie exactly halfway between two FP32 numbers (G = 1, S = 0). RNE then picks the neighbor whose last significand bit is 0. For 1.0 + 2^-24 that is 1.0 itself (0x3F800000), so the result rounds down. For (1 + 2^-23) + 2^-24 the lower neighbor 0x3F800001 is odd, so the result rounds up to 0x3F800002.

</details>

5. A warp executes `SSY join`, then a `BZ` that is taken by lanes 0–3 and not taken by lanes 4–7. What is on its SIMT stack, and what are its PC and active mask right after the BZ?

<details>
<summary>Answer</summary>

The stack holds, bottom to top, {SYNC, join, 0xFF} and {DIV, BZ address + 4, 0xF0}. The warp continues at the branch target with active mask 0x0F (lanes 0–3).

</details>

6. Workgroup of 32 threads: warps 0–3. Warp 3 executes `EXIT` early while warps 0–2 will later execute `BAR`. Does the barrier complete? Why is this the right behavior?

<details>
<summary>Answer</summary>

Yes. The release condition is that every warp that is still running has arrived; an exited warp is not running, so it counts as arrived. A warp that has finished can never reach the barrier, so waiting for it would deadlock the workgroup.

</details>

## Further Reading

- David A. Patterson and John L. Hennessy, *Computer Organization and Design* (RISC-V edition), Morgan Kaufmann. Pipelining, hazards and forwarding in a scalar pipeline, the background for this chapter.
- Jean-Michel Muller et al., *Handbook of Floating-Point Arithmetic*, Birkhäuser, 2nd ed., 2018. Rounding, FMA and hardware algorithms in depth.
- IEEE Std 754-2019, *IEEE Standard for Floating-Point Arithmetic*. The definition that Ember simplifies.
- Tor M. Aamodt, Wilson Wai Lun Fung and Timothy G. Rogers, *General-Purpose Graphics Processor Architectures*, Morgan & Claypool, 2018. SIMT stacks, scoreboards and warp scheduling in real GPUs.
- Wilson W. L. Fung, Ivan Sham, George Yuan and Tor M. Aamodt, "Dynamic Warp Formation and Scheduling for Efficient GPU Control Flow", MICRO 2007. Describes the post-dominator reconvergence stack on which Ember's SIMT stack is modeled.

---

[← Previous: Specifying Our GPU](27-specifying-our-gpu.md) · [Index](README.md) · [Next: Building the Memory Subsystem in RTL →](29-memory-subsystem-rtl.md)
