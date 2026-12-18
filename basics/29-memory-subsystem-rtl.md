# Chapter 29: Building the Memory Subsystem in RTL

> **Part VII: Designing Our Own GPU** · [← Previous: Building the Compute Core in RTL](28-compute-core-rtl.md) · [Index](README.md) · [Next: Assembling the Chip →](30-assembling-the-chip.md)

A GPU core is only as fast as the data that reaches it. This chapter builds every part of Ember's memory system in SystemVerilog: the banked shared memory, the coalescer, the load/store unit, the two L1 caches, the arbiter that shares one DRAM path among all cores, the atomic unit, and the wrapper that turns cache-line requests into AXI4 bursts for the DDR3 controller. The design choices are those of [Chapter 27](27-specifying-our-gpu.md): word-sized accesses only, blocking write-through caches, one memory transaction in flight at a time, and atomics performed next to memory. They make the RTL short and easy to verify, and the last sections measure what they cost in latency and bandwidth. The general ideas behind each block are in Chapters [12](12-shared-memory-and-caches.md) and [13](13-load-store-path.md); here we build them.

**What you'll learn**

- How an 8-bank shared memory serves a whole warp in one cycle, and how it serializes bank conflicts while broadcasting repeated words.
- How a coalescer turns 8 lane addresses into one request per distinct 64-byte line, and how the LSU sequences loads, stores and atomics.
- How a direct-mapped, write-through, no-write-allocate L1 cache works at the level of tag RAM, data RAM and a four-state controller.
- How a round-robin arbiter and an atomic unit next to memory make `ATOMADD` atomic across all cores.
- How to wrap a vendor DDR3 controller behind a simple line-request interface, and what one-transaction-at-a-time costs in bandwidth.

---

## 29.1 The memory path at a glance

Every memory access of a kernel starts in a core's LSU. Shared-memory accesses stay inside the core. Global accesses go through the coalescer to the L1 data cache; misses, all stores and all atomics leave the core through its data port. Instruction fetches go through the L1 instruction cache, whose misses leave through the instruction port. The eight ports (two per core) meet at the memory arbiter, which passes one request at a time to the atomic unit and on to the memory controller wrapper.

![Figure 29.1: The Ember memory path](images/ch29-memory-path.svg)

*Figure 29.1: From the L1 caches to DRAM. Eight cache ports share one path. The arbiter grants one port at a time, the atomic unit executes `ATOMADD` and passes reads and writes through, and the wrapper speaks AXI4 to the DDR3 controller.*

All the blocks between the caches and the wrapper speak the same small **line bus**. A request carries a whole 64-byte line; a response returns one.

| Signal | Width | Direction | Meaning |
|---|---|---|---|
| `req_valid`, `req_ready` | 1 each | → / ← | handshake |
| `req_cmd` | 2 | → | `MEM_READ`, `MEM_WRITE` or `MEM_ATOMADD` |
| `req_addr` | 32 | → | line address (low 6 bits 0); for `MEM_ATOMADD` the word address |
| `req_wdata` | 512 | → | write data, placed at its position in the line; for `MEM_ATOMADD` the addend in bits [31:0] |
| `req_wstrb` | 64 | → | one byte enable per byte of the line (writes only) |
| `resp_valid` | 1 | ← | one-cycle pulse: read data ready, write done, or atomic done |
| `resp_rdata` | 512 | ← | the line (`MEM_READ`) or the old value in bits [31:0] (`MEM_ATOMADD`) |

*Table 29.1: The line bus used by the caches, arbiter, atomic unit and wrapper. Every port has at most one request outstanding, and responses come back in order.*

Wide buses are cheap inside an FPGA and make every block simpler: a cache refill is one transfer, and a coalesced store of eight words is one write with byte enables.

## 29.2 Shared memory

Shared memory is 16 KiB per core, split into 8 **banks** of 32-bit words: bank = (addr >> 2) & 7, and the row within the bank is addr >> 5. Each bank is one block RAM with one access per cycle, so 8 lanes that hit 8 different banks are served in a single cycle. When several lanes need *different* words of the same bank, that is a **bank conflict**, and the module serves them in successive **passes**. When several lanes need the *same* word, one read serves them all (**broadcast**).

The rule for one pass is simple. In each bank, the lowest-numbered pending lane chooses the row. Every pending lane that wants exactly that row of that bank is served in this pass. The pass repeats until no lane is pending. The number of passes is therefore the largest number of distinct words any single bank must deliver, which is the rule of Chapter 27.

![Figure 29.2: Shared-memory banking](images/ch29-smem-banking.svg)

*Figure 29.2: Three warp accesses. Stride 1: each lane hits its own bank, one pass. Stride 2 words: lanes pair up in banks 0, 2, 4 and 6 and need two different words each, two passes. All lanes reading one word: one read, broadcast to all, one pass.*

| Access (word index per lane *i*) | Passes |
|---|---|
| *i* (stride 1) | 1 |
| 2*i* | 2 |
| 3*i* | 1 (3 and 8 share no factor, so the 8 lanes land in 8 different banks) |
| 4*i* | 4 |
| 8*i* | 8 |
| the same word for every lane | 1 |

*Table 29.2: Passes for common strides. The pass algorithm was checked against "maximum number of distinct words per bank" on 20,000 random access patterns.*

```systemverilog
// ember_shared_mem.sv: 16 KiB shared memory, 8 banks of 32-bit words.
//   Bank = (addr >> 2) & 7. Lanes that want different words of one bank are served in separate
//   passes (one pass per extra word); lanes that want the same word share it (broadcast).
module ember_shared_mem
  import ember_pkg::*;
(
  input  logic  clk,
  input  logic  rst_n,
  input  logic  req_valid,
  output logic  req_ready,
  input  logic  req_write,
  input  mask_t req_mask,
  input  vec_t  req_addr,      // byte offsets; bits [13:2] are used (aligned, wraps at 16 KiB)
  input  vec_t  req_wdata,
  output logic  resp_valid,    // one-cycle pulse; resp_rdata valid with it (loads)
  output vec_t  resp_rdata
);
  localparam int BANK_W = $clog2(SMEM_BANKS);                 // 3
  localparam int ROWS   = SMEM_BYTES / (4 * SMEM_BANKS);       // 512 words per bank
  localparam int ROW_W  = $clog2(ROWS);                        // 9

  typedef enum logic [1:0] { S_IDLE, S_PASS, S_DONE } state_t;
  state_t state;

  logic                             q_write;
  vec_t                             q_wdata, rdata_q;
  mask_t                            pending;   // lanes not served yet
  mask_t                            got;       // lanes served by the previous pass: data arrives now
  logic [WARP_SIZE-1:0][BANK_W-1:0] lane_bank;
  logic [WARP_SIZE-1:0][ROW_W-1:0]  lane_row;

  // ---------------- one pass ----------------
  logic [SMEM_BANKS-1:0]            bank_en;
  logic [SMEM_BANKS-1:0][ROW_W-1:0] bank_row;
  logic [SMEM_BANKS-1:0][31:0]      bank_wdata, bank_dout;
  mask_t                            served;

  always_comb begin
    bank_en    = '0;
    bank_row   = '0;
    bank_wdata = '0;
    // in each bank, the lowest-numbered pending lane chooses the word (row) for this pass
    for (int l = WARP_SIZE-1; l >= 0; l--) begin
      if (pending[l]) begin
        bank_en[lane_bank[l]]  = (state == S_PASS);
        bank_row[lane_bank[l]] = lane_row[l];
      end
    end
    // every pending lane that wants exactly that word is served now
    for (int l = 0; l < WARP_SIZE; l++) begin
      served[l] = pending[l] && (bank_row[lane_bank[l]] == lane_row[l]);
      if (served[l]) bank_wdata[lane_bank[l]] = q_wdata[l];   // same word: highest lane wins
    end
  end

  // ---------------- the banks: one block RAM each, one access per cycle ----------------
  for (genvar b = 0; b < SMEM_BANKS; b++) begin : g_bank
    logic [31:0] mem [ROWS];
    logic [31:0] dout;
    always_ff @(posedge clk) begin
      if (bank_en[b]) begin
        if (q_write) mem[bank_row[b]] <= bank_wdata[b];
        dout <= mem[bank_row[b]];
      end
    end
    assign bank_dout[b] = dout;
  end

  // read data of the previous pass is on bank_dout now; earlier passes are in rdata_q
  always_comb begin
    for (int l = 0; l < WARP_SIZE; l++)
      resp_rdata[l] = got[l] ? bank_dout[lane_bank[l]] : rdata_q[l];
  end

  assign req_ready  = (state == S_IDLE);
  assign resp_valid = (state == S_DONE);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state   <= S_IDLE;
      got     <= '0;
      pending <= '0;
    end else begin
      for (int l = 0; l < WARP_SIZE; l++)
        if (got[l]) rdata_q[l] <= bank_dout[lane_bank[l]];
      got <= '0;
      case (state)
        S_IDLE: if (req_valid) begin
          q_write <= req_write;
          q_wdata <= req_wdata;
          pending <= req_mask;
          for (int l = 0; l < WARP_SIZE; l++) begin
            lane_bank[l] <= req_addr[l][BANK_W+1:2];               // addr[4:2]
            lane_row[l]  <= req_addr[l][BANK_W+ROW_W+1:BANK_W+2];  // addr[13:5]
          end
          state <= (req_mask == '0) ? S_DONE : S_PASS;
        end
        S_PASS: begin
          got     <= served;
          pending <= pending & ~served;
          if ((pending & ~served) == '0) state <= S_DONE;
        end
        S_DONE:  state <= S_IDLE;
        default: state <= S_IDLE;
      endcase
    end
  end
endmodule
```

The module runs a small state machine: **IDLE** accepts a request and records each lane's bank and row; **PASS** runs one pass per cycle; **DONE** presents the result for one cycle. Because block RAM reads are synchronous, the data for the lanes served in one pass appears on the bank outputs in the *next* cycle. The `got` mask remembers which lanes those were, and their data is copied into `rdata_q`. In the DONE cycle the response combines `rdata_q` (earlier passes) with the bank outputs (the last pass).

Two details need a decision that Chapter 27 does not spell out. If several active lanes *store* to the same word, the highest-numbered lane's value is written. And the address wraps at 16 KiB, because only bits [13:2] are used. A conflict-free access takes three cycles inside this module (IDLE, PASS, DONE), so the bank array reaches its peak of 8 words per cycle only during the passes. A faster design would overlap the next request's IDLE with the current DONE.

## 29.3 The coalescer

For global memory the unit of transfer is the 64-byte line, not the bank. The coalescer looks at the 8 lane addresses and the mask of lanes still pending, picks the line of the lowest pending lane, and reports which pending lanes fall into that same line. The LSU sends one request for that group, removes the group from the pending mask and repeats.

![Figure 29.3: Coalescing lane addresses into line requests](images/ch29-coalescing.svg)

*Figure 29.3: Unit stride needs one request; a 16-byte stride touches two lines and needs two; scattered addresses need one request per distinct line, taken in the order of the lowest pending lane.*

```systemverilog
// ember_coalescer.sv: choose the next 64-byte line to request, and the lanes it serves
module ember_coalescer
  import ember_pkg::*;
(
  input  mask_t       pending,   // lanes not served yet
  input  vec_t        addr,      // byte address of every lane
  output logic        any,       // at least one lane is pending
  output logic [25:0] line,      // addr[31:6] of the next line
  output mask_t       group      // pending lanes whose address lies in that line
);
  always_comb begin
    any  = 1'b0;
    line = '0;
    // the lowest-numbered pending lane chooses the line
    for (int l = WARP_SIZE-1; l >= 0; l--) begin
      if (pending[l]) begin
        any  = 1'b1;
        line = addr[l][31:6];
      end
    end
    // every pending lane in the same line goes in the same request
    for (int l = 0; l < WARP_SIZE; l++)
      group[l] = pending[l] && (addr[l][31:6] == line);
  end
endmodule
```

The coalescer is purely combinational. It is cheap because a GPU warp in Ember has only 8 lanes; at 32 lanes, real GPUs use more elaborate structures (Chapter 13).

## 29.4 The load/store unit

The LSU accepts one memory instruction at a time from the X stage and runs it to completion. It computes the 8 addresses (`rs1 + sext(imm)` per lane, or just `rs1` for `ATOMADD`, whose immediate is 0), checks alignment, and then follows one of three paths:

- **Shared memory** (`LDS`, `STS`): one request to `ember_shared_mem` with all 8 lanes.
- **Global memory** (`LDW`, `STW`): one L1 request per distinct line, as chosen by the coalescer. A store builds a 512-bit line image with one word per lane and byte enables for exactly those words.
- **Atomics** (`ATOMADD`): one request per active lane, in lane order, straight through the L1 to the atomic unit.

When a load or an atomic has all its results, the LSU raises `wb_valid` and waits until the W stage takes the result in a free write slot (Chapter 28, Section 28.5). Stores, and loads to `r0`, skip that step.

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> SMEM_REQ: LDS / STS
    IDLE --> GLB_REQ: LDW / STW
    IDLE --> ATOM_REQ: ATOMADD
    IDLE --> IDLE: misaligned (ERROR 3)
    SMEM_REQ --> SMEM_WAIT: accepted
    SMEM_WAIT --> WB: LDS done
    SMEM_WAIT --> IDLE: STS done
    GLB_REQ --> GLB_WAIT: line request accepted
    GLB_WAIT --> GLB_REQ: lanes still pending
    GLB_WAIT --> WB: LDW done
    GLB_WAIT --> IDLE: STW done
    ATOM_REQ --> ATOM_WAIT: accepted
    ATOM_WAIT --> ATOM_REQ: lanes still pending
    ATOM_WAIT --> WB: last lane done
    WB --> IDLE: write port free
```

*Figure 29.4: The LSU state machine. Each memory instruction runs to completion before the next one is accepted.*

```systemverilog
// ember_lsu.sv: load/store unit. One memory instruction at a time, all 8 lanes.
//   LDS/STS: one request to shared memory (the banks resolve conflicts).
//   LDW/STW: one L1 request per distinct 64-byte line, in sequence (coalescing).
//   ATOMADD: one request per active lane, in lane order, executed at the memory side.
module ember_lsu
  import ember_pkg::*;
(
  input  logic                  clk,
  input  logic                  rst_n,
  // instruction from the X stage
  input  logic                  in_valid,
  input  opcode_t               in_op,        // OP_LDW, OP_STW, OP_LDS, OP_STS or OP_ATOMADD
  input  logic [WID_W-1:0]      in_wid,
  input  logic [REG_W-1:0]      in_rd,
  input  logic                  in_we,
  input  mask_t                 in_mask,
  input  vec_t                  in_base,      // rs1 of every lane
  input  vec_t                  in_data,      // rs2 of every lane: store data or atomic addend
  input  logic [31:0]           in_imm,
  output logic                  busy,
  output logic                  misaligned,   // pulse: ERROR 3; the instruction is dropped
  // result for the register file
  output logic                  wb_valid,
  input  logic                  wb_ready,
  output logic [WID_W-1:0]      wb_wid,
  output logic [REG_W-1:0]      wb_rd,
  output mask_t                 wb_mask,
  output vec_t                  wb_data,
  // shared memory
  output logic                  sm_req_valid,
  input  logic                  sm_req_ready,
  output logic                  sm_req_write,
  output mask_t                 sm_req_mask,
  output vec_t                  sm_req_addr,
  output vec_t                  sm_req_wdata,
  input  logic                  sm_resp_valid,
  input  vec_t                  sm_resp_rdata,
  // L1 data cache
  output logic                  dc_req_valid,
  input  logic                  dc_req_ready,
  output mem_cmd_t              dc_req_cmd,
  output logic [31:0]           dc_req_addr,
  output logic [LINE_BITS-1:0]  dc_req_wdata,
  output logic [LINE_BYTES-1:0] dc_req_wstrb,
  input  logic                  dc_resp_valid,
  input  logic [LINE_BITS-1:0]  dc_resp_rdata
);
  typedef enum logic [2:0] {
    S_IDLE, S_SMEM_REQ, S_SMEM_WAIT, S_GLB_REQ, S_GLB_WAIT, S_ATOM_REQ, S_ATOM_WAIT, S_WB
  } state_t;
  state_t state;

  opcode_t           q_op;
  logic [WID_W-1:0]  q_wid;
  logic [REG_W-1:0]  q_rd;
  logic              q_we;
  mask_t             q_mask, pending, cur_group;
  vec_t              q_addr, q_data, result;
  logic [LANE_W-1:0] cur_lane;

  // ---------------- address generation and alignment check (during X) ----------------
  vec_t  addr;
  mask_t bad;
  always_comb begin
    for (int l = 0; l < WARP_SIZE; l++) begin
      addr[l] = in_base[l] + in_imm;
      bad[l]  = in_mask[l] && (addr[l][1:0] != 2'b00);
    end
  end

  // ---------------- coalescer: next line and the lanes in it ----------------
  logic        co_any;
  logic [25:0] co_line;
  mask_t       co_group;
  ember_coalescer u_coal (.pending(pending), .addr(q_addr), .any(co_any), .line(co_line), .group(co_group));

  // ---------------- lowest pending lane (atomics go one lane at a time) ----------------
  logic [LANE_W-1:0] first_lane;
  always_comb begin
    first_lane = '0;
    for (int l = WARP_SIZE-1; l >= 0; l--) if (pending[l]) first_lane = LANE_W'(l);
  end

  // ---------------- store data for the current line: a word per lane plus byte enables ----------------
  logic [LINE_BITS-1:0]  st_data;
  logic [LINE_BYTES-1:0] st_strb;
  always_comb begin
    st_data = '0;
    st_strb = '0;
    for (int l = 0; l < WARP_SIZE; l++) begin          // a higher lane overwrites a lower one
      if (co_group[l]) begin
        st_data[q_addr[l][5:2]*32 +: 32] = q_data[l];
        st_strb[q_addr[l][5:2]*4  +: 4]  = 4'hF;
      end
    end
  end

  // ---------------- requests ----------------
  assign sm_req_valid = (state == S_SMEM_REQ);
  assign sm_req_write = (q_op == OP_STS);
  assign sm_req_mask  = q_mask;
  assign sm_req_addr  = q_addr;
  assign sm_req_wdata = q_data;

  always_comb begin
    dc_req_valid = 1'b0;
    dc_req_cmd   = MEM_READ;
    dc_req_addr  = {co_line, 6'd0};
    dc_req_wdata = st_data;
    dc_req_wstrb = st_strb;
    if (state == S_GLB_REQ) begin
      dc_req_valid = 1'b1;
      dc_req_cmd   = (q_op == OP_STW) ? MEM_WRITE : MEM_READ;
    end else if (state == S_ATOM_REQ) begin
      dc_req_valid = 1'b1;
      dc_req_cmd   = MEM_ATOMADD;
      dc_req_addr  = q_addr[first_lane];
      dc_req_wdata = {{(LINE_BITS-32){1'b0}}, q_data[first_lane]};
      dc_req_wstrb = '0;
    end
  end

  assign busy       = (state != S_IDLE);
  assign misaligned = (state == S_IDLE) && in_valid && (bad != '0);
  assign wb_valid   = (state == S_WB);
  assign wb_wid     = q_wid;
  assign wb_rd      = q_rd;
  assign wb_mask    = q_mask;
  assign wb_data    = result;

  // ---------------- sequencing ----------------
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state <= S_IDLE;
    end else begin
      case (state)
        S_IDLE: if (in_valid && bad == '0) begin
          q_op    <= in_op;
          q_wid   <= in_wid;
          q_rd    <= in_rd;
          q_we    <= in_we;
          q_mask  <= in_mask;
          q_addr  <= addr;
          q_data  <= in_data;
          pending <= in_mask;
          case (in_op)
            OP_LDS, OP_STS: state <= S_SMEM_REQ;
            OP_ATOMADD:     state <= S_ATOM_REQ;
            default:        state <= S_GLB_REQ;           // OP_LDW, OP_STW
          endcase
        end
        // ---- shared memory ----
        S_SMEM_REQ:  if (sm_req_ready) state <= S_SMEM_WAIT;
        S_SMEM_WAIT: if (sm_resp_valid) begin
          result <= sm_resp_rdata;
          state  <= (q_op == OP_LDS && q_we) ? S_WB : S_IDLE;
        end
        // ---- global memory: one request per distinct line ----
        S_GLB_REQ: if (dc_req_ready) begin
          cur_group <= co_group;
          state     <= S_GLB_WAIT;
        end
        S_GLB_WAIT: if (dc_resp_valid) begin
          for (int l = 0; l < WARP_SIZE; l++)
            if (cur_group[l]) result[l] <= dc_resp_rdata[q_addr[l][5:2]*32 +: 32];
          pending <= pending & ~cur_group;
          if ((pending & ~cur_group) != '0) state <= S_GLB_REQ;
          else state <= (q_op == OP_LDW && q_we) ? S_WB : S_IDLE;
        end
        // ---- atomics: lane by lane, in lane order ----
        S_ATOM_REQ: if (dc_req_ready) begin
          cur_lane <= first_lane;
          state    <= S_ATOM_WAIT;
        end
        S_ATOM_WAIT: if (dc_resp_valid) begin
          result[cur_lane]  <= dc_resp_rdata[31:0];       // the old value
          pending[cur_lane] <= 1'b0;
          if ((pending & ~(mask_t'(1) << cur_lane)) != '0) state <= S_ATOM_REQ;
          else state <= q_we ? S_WB : S_IDLE;
        end
        // ---- hand the result to the W stage ----
        S_WB: if (wb_ready) state <= S_IDLE;
        default: state <= S_IDLE;
      endcase
    end
  end
endmodule
```

A misaligned address by any active lane is reported in the same cycle the instruction arrives (the `misaligned` pulse), and the LSU does not start the access at all. The core latches ERROR 3 and drains (Chapter 28, Section 28.10). Inactive lanes are ignored everywhere: they never set `bad`, never join a coalescer group and never get a register write, because the write mask is the instruction's active mask.

## 29.5 The L1 caches

Both L1 caches have the same geometry: 4 KiB, **direct-mapped**, 64-byte lines, so 64 lines. A 32-bit address splits into a 20-bit tag, a 6-bit index that selects the line, a 4-bit word number within the line and 2 byte bits. Each cache has a valid bit per line (flip-flops, so that "invalidate all" takes one cycle), a tag RAM of 64 × 20 bits and a data RAM of 64 × 512 bits.

![Figure 29.5: Cache address split, arrays and the D-cache controller](images/ch29-cache.svg)

*Figure 29.5: The index selects one line in each array; a hit means that line is valid and its stored tag equals the address tag. The D-cache controller answers read hits in LOOKUP and sends read misses, all stores and all atomics to memory.*

### The instruction cache

The I-cache is read-only. A request is accepted in IDLE; the tag and data RAMs are read at the clock edge; in the next cycle (LOOKUP) the tag is compared. On a hit the instruction is returned and, if the fetch unit already has the next request, it is accepted in the same cycle, so back-to-back hits deliver one instruction per cycle. On a miss the cache requests the line from memory (MISS), waits for it (REFILL), writes it into the arrays, sets the valid bit and returns the requested word directly from the memory response.

```systemverilog
// ember_icache.sv: 4 KiB direct-mapped instruction cache, 64-byte lines, one miss at a time.
//   Back-to-back hits are pipelined: one instruction per cycle.
module ember_icache
  import ember_pkg::*;
(
  input  logic                 clk,
  input  logic                 rst_n,
  input  logic                 invalidate,      // kernel launch: drop every line
  // fetch side
  input  logic                 req_valid,
  output logic                 req_ready,
  input  logic [31:0]          req_addr,
  output logic                 resp_valid,
  output logic [31:0]          resp_inst,
  // memory side (read-only port of ember_mem_arbiter)
  output logic                 mem_req_valid,
  input  logic                 mem_req_ready,
  output logic [31:0]          mem_req_addr,
  input  logic                 mem_resp_valid,
  input  logic [LINE_BITS-1:0] mem_resp_rdata,
  output logic                 idle
);
  // address split: | tag [31:12] | index [11:6] | word [5:2] | byte [1:0] |
  localparam int IDX_W = $clog2(CACHE_LINES);   // 6
  localparam int OFF_W = $clog2(LINE_BYTES);    // 6
  localparam int TAG_W = 32 - IDX_W - OFF_W;    // 20

  typedef enum logic [1:0] { S_IDLE, S_LOOKUP, S_MISS, S_REFILL } state_t;
  state_t state;

  logic [31:0]            q_addr;               // address being looked up
  logic [IDX_W-1:0]       q_idx;
  logic [TAG_W-1:0]       q_tag;
  logic [3:0]             q_word;
  logic [CACHE_LINES-1:0] valid;
  logic [TAG_W-1:0]       tag_q;                // tag RAM output
  logic [LINE_BITS-1:0]   line_q;               // data RAM output
  logic                   hit, rd_en, fill;

  assign q_idx  = q_addr[OFF_W +: IDX_W];
  assign q_tag  = q_addr[31 -: TAG_W];
  assign q_word = q_addr[5:2];

  assign hit       = valid[q_idx] && (tag_q == q_tag);
  assign req_ready = (state == S_IDLE) || (state == S_LOOKUP && hit);
  assign rd_en     = req_valid && req_ready;
  assign fill      = (state == S_REFILL) && mem_resp_valid;

  // tag and data RAMs: read at the new request's index, written on a refill
  logic [TAG_W-1:0]     tag_mem  [CACHE_LINES];
  logic [LINE_BITS-1:0] data_mem [CACHE_LINES];
  always_ff @(posedge clk) begin
    if (fill)  tag_mem[q_idx] <= q_tag;
    if (rd_en) tag_q <= tag_mem[req_addr[OFF_W +: IDX_W]];
  end
  always_ff @(posedge clk) begin
    if (fill)  data_mem[q_idx] <= mem_resp_rdata;
    if (rd_en) line_q <= data_mem[req_addr[OFF_W +: IDX_W]];
  end

  // a hit answers from the RAM; a miss answers with the refilled line as it arrives
  assign resp_valid    = (state == S_LOOKUP && hit) || fill;
  assign resp_inst     = fill ? mem_resp_rdata[q_word*32 +: 32] : line_q[q_word*32 +: 32];
  assign mem_req_valid = (state == S_MISS);
  assign mem_req_addr  = {q_addr[31:OFF_W], {OFF_W{1'b0}}};
  assign idle          = (state == S_IDLE);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state <= S_IDLE;
      valid <= '0;
    end else begin
      case (state)
        S_IDLE: if (rd_en) begin
          q_addr <= req_addr;
          state  <= S_LOOKUP;
        end
        S_LOOKUP: if (hit) begin
          if (rd_en) q_addr <= req_addr;        // the next lookup has already started
          else       state  <= S_IDLE;
        end else begin
          state <= S_MISS;
        end
        S_MISS:   if (mem_req_ready) state <= S_REFILL;
        S_REFILL: if (mem_resp_valid) begin
          valid[q_idx] <= 1'b1;
          state        <= S_IDLE;
        end
        default: state <= S_IDLE;
      endcase
      if (invalidate) valid <= '0;
    end
  end
endmodule
```

### The data cache

The D-cache follows Chapter 27's policies:

- **Write-through:** every store goes to memory, so DRAM always holds the latest data and the host needs no flush after a kernel.
- **No write-allocate:** a store that misses does not bring the line into the cache.
- **Store hit updates the line:** a store that hits merges its bytes into the cached line (using the byte enables) in the LOOKUP cycle, then goes to memory as well.
- **Atomics invalidate:** an `ATOMADD` that hits clears the line's valid bit, because the atomic changes memory behind the cache's back. Then it goes to memory.
- **Blocking:** one request at a time.
- **Invalidate all at launch:** the `invalidate` input (driven at kernel start) clears every valid bit.

```systemverilog
// ember_dcache.sv: 4 KiB direct-mapped L1 data cache, 64-byte lines.
//   Write-through, no-write-allocate, blocking (one request at a time).
module ember_dcache
  import ember_pkg::*;
(
  input  logic                  clk,
  input  logic                  rst_n,
  input  logic                  invalidate,     // kernel launch: drop every line
  // LSU side
  input  logic                  req_valid,
  output logic                  req_ready,
  input  mem_cmd_t              req_cmd,        // MEM_READ, MEM_WRITE or MEM_ATOMADD
  input  logic [31:0]           req_addr,       // line address (READ/WRITE), word address (ATOMADD)
  input  logic [LINE_BITS-1:0]  req_wdata,      // WRITE: line data; ATOMADD: addend in [31:0]
  input  logic [LINE_BYTES-1:0] req_wstrb,      // WRITE: byte enables
  output logic                  resp_valid,
  output logic [LINE_BITS-1:0]  resp_rdata,     // READ: the line; ATOMADD: old value in [31:0]
  // memory side (port of ember_mem_arbiter)
  output logic                  mem_req_valid,
  input  logic                  mem_req_ready,
  output mem_cmd_t              mem_req_cmd,
  output logic [31:0]           mem_req_addr,
  output logic [LINE_BITS-1:0]  mem_req_wdata,
  output logic [LINE_BYTES-1:0] mem_req_wstrb,
  input  logic                  mem_resp_valid,
  input  logic [LINE_BITS-1:0]  mem_resp_rdata,
  output logic                  idle
);
  localparam int IDX_W = $clog2(CACHE_LINES);
  localparam int OFF_W = $clog2(LINE_BYTES);
  localparam int TAG_W = 32 - IDX_W - OFF_W;

  typedef enum logic [1:0] { S_IDLE, S_LOOKUP, S_MEM_REQ, S_MEM_WAIT } state_t;
  state_t state;

  mem_cmd_t               q_cmd;
  logic [31:0]            q_addr;
  logic [LINE_BITS-1:0]   q_wdata;
  logic [LINE_BYTES-1:0]  q_wstrb;
  logic [IDX_W-1:0]       q_idx;
  logic [TAG_W-1:0]       q_tag;
  logic [CACHE_LINES-1:0] valid;
  logic [TAG_W-1:0]       tag_q;
  logic [LINE_BITS-1:0]   line_q, merged, data_wval;
  logic                   hit, rd_en, tag_we, data_we;

  assign q_idx     = q_addr[OFF_W +: IDX_W];
  assign q_tag     = q_addr[31 -: TAG_W];
  assign hit       = valid[q_idx] && (tag_q == q_tag);
  assign req_ready = (state == S_IDLE);
  assign rd_en     = req_valid && req_ready;

  // a store that hits updates the cached copy too (byte enables select the words)
  always_comb begin
    merged = line_q;
    for (int i = 0; i < LINE_BYTES; i++)
      if (q_wstrb[i]) merged[i*8 +: 8] = q_wdata[i*8 +: 8];
  end

  // one RAM write port: refill after a read miss, or update after a write hit
  assign tag_we    = (state == S_MEM_WAIT) && mem_resp_valid && (q_cmd == MEM_READ);
  assign data_we   = tag_we || ((state == S_LOOKUP) && (q_cmd == MEM_WRITE) && hit);
  assign data_wval = tag_we ? mem_resp_rdata : merged;

  logic [TAG_W-1:0]     tag_mem  [CACHE_LINES];
  logic [LINE_BITS-1:0] data_mem [CACHE_LINES];
  always_ff @(posedge clk) begin
    if (tag_we) tag_mem[q_idx] <= q_tag;
    if (rd_en)  tag_q <= tag_mem[req_addr[OFF_W +: IDX_W]];
  end
  always_ff @(posedge clk) begin
    if (data_we) data_mem[q_idx] <= data_wval;
    if (rd_en)   line_q <= data_mem[req_addr[OFF_W +: IDX_W]];
  end

  assign resp_valid = ((state == S_LOOKUP) && (q_cmd == MEM_READ) && hit) ||
                      ((state == S_MEM_WAIT) && mem_resp_valid);
  assign resp_rdata = (state == S_LOOKUP) ? line_q : mem_resp_rdata;

  // to memory: the line on a read miss, every store (write-through), every atomic
  assign mem_req_valid = (state == S_MEM_REQ);
  assign mem_req_cmd   = q_cmd;
  assign mem_req_addr  = (q_cmd == MEM_ATOMADD) ? q_addr : {q_addr[31:OFF_W], {OFF_W{1'b0}}};
  assign mem_req_wdata = q_wdata;
  assign mem_req_wstrb = q_wstrb;
  assign idle          = (state == S_IDLE);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state <= S_IDLE;
      valid <= '0;
    end else begin
      case (state)
        S_IDLE: if (rd_en) begin
          q_cmd   <= req_cmd;
          q_addr  <= req_addr;
          q_wdata <= req_wdata;
          q_wstrb <= req_wstrb;
          state   <= S_LOOKUP;
        end
        S_LOOKUP: begin
          if (q_cmd == MEM_READ && hit) state <= S_IDLE;       // read hit: answered this cycle
          else                          state <= S_MEM_REQ;    // read miss, store, atomic
          if (q_cmd == MEM_ATOMADD && hit) valid[q_idx] <= 1'b0;  // the atomic makes our copy stale
        end
        S_MEM_REQ:  if (mem_req_ready) state <= S_MEM_WAIT;
        S_MEM_WAIT: if (mem_resp_valid) begin
          if (q_cmd == MEM_READ) valid[q_idx] <= 1'b1;         // refill complete
          state <= S_IDLE;
        end
        default: state <= S_IDLE;
      endcase
      if (invalidate) valid <= '0;
    end
  end
endmodule
```

The data RAM has one write port, shared by refills (in MEM_WAIT) and store hits (in LOOKUP). The two can never happen in the same cycle, because the controller is in only one state at a time.

### Mapping to the FPGA

The tag RAM (64 × 20) is small and maps to distributed RAM. The data RAM is the awkward one: 64 entries of 512 bits is only 32 Kbit, but block RAM primitives are at most 72 bits wide, so a 512-bit-wide memory needs about 8 block RAMs of 36 Kbit used at a fraction of their depth, or on the order of 500 to 1,000 LUTs as distributed RAM. Synthesis tools usually pick distributed RAM for such shallow memories, and an attribute (`ram_style` in the vendor's tool) can force the choice. Chapter 27's block RAM budget assumed narrower cache arrays (1 to 4 blocks per cache); the full-line-wide arrays used here trade that efficiency for a one-cycle refill and a one-cycle lookup of a whole line. A more economical design would read and write the data RAM 128 bits at a time over four cycles, matching the AXI beat width.

## 29.6 The memory arbiter

The arbiter has 8 ports: port 2*c* is core *c*'s I-cache and port 2*c*+1 its D-cache. It picks a requesting port round-robin, forwards its request, waits for the response, returns it to that port only, and moves the round-robin pointer past it. It never has more than one transaction in flight.

```systemverilog
// ember_mem_arbiter.sv: round-robin arbiter. Every core's I-cache and D-cache port shares one
//   path to memory. One transaction at a time; the response goes back to the port that asked.
module ember_mem_arbiter
  import ember_pkg::*;
#(
  parameter int NUM_PORTS = 2 * NUM_CORES      // port 2c: I-cache of core c; port 2c+1: D-cache
)(
  input  logic                                 clk,
  input  logic                                 rst_n,
  // requesters (each holds its request stable until ready, and has one request outstanding)
  input  logic [NUM_PORTS-1:0]                 req_valid,
  output logic [NUM_PORTS-1:0]                 req_ready,
  input  logic [NUM_PORTS-1:0][1:0]            req_cmd,      // mem_cmd_t values
  input  logic [NUM_PORTS-1:0][31:0]           req_addr,
  input  logic [NUM_PORTS-1:0][LINE_BITS-1:0]  req_wdata,
  input  logic [NUM_PORTS-1:0][LINE_BYTES-1:0] req_wstrb,
  output logic [NUM_PORTS-1:0]                 resp_valid,
  output logic [LINE_BITS-1:0]                 resp_rdata,   // shared; resp_valid says whose
  // toward memory (ember_atomic_unit)
  output logic                                 m_req_valid,
  input  logic                                 m_req_ready,
  output mem_cmd_t                             m_req_cmd,
  output logic [31:0]                          m_req_addr,
  output logic [LINE_BITS-1:0]                 m_req_wdata,
  output logic [LINE_BYTES-1:0]                m_req_wstrb,
  input  logic                                 m_resp_valid,
  input  logic [LINE_BITS-1:0]                 m_resp_rdata
);
  localparam int PW = (NUM_PORTS > 1) ? $clog2(NUM_PORTS) : 1;

  typedef enum logic [1:0] { S_IDLE, S_REQ, S_WAIT } state_t;
  state_t        state;
  logic [PW-1:0] grant, rr_ptr, pick;
  logic          pick_valid;

  // round-robin: the first requesting port at or after rr_ptr
  always_comb begin : rr_pick
    int idx;
    pick_valid = 1'b0;
    pick       = '0;
    for (int k = 0; k < NUM_PORTS; k++) begin
      idx = (int'(rr_ptr) + k) % NUM_PORTS;
      if (!pick_valid && req_valid[idx]) begin
        pick_valid = 1'b1;
        pick       = PW'(idx);
      end
    end
  end

  // the granted port's request passes straight through
  assign m_req_valid = (state == S_REQ);
  assign m_req_cmd   = mem_cmd_t'(req_cmd[grant]);
  assign m_req_addr  = req_addr[grant];
  assign m_req_wdata = req_wdata[grant];
  assign m_req_wstrb = req_wstrb[grant];
  assign resp_rdata  = m_resp_rdata;

  always_comb begin
    req_ready  = '0;
    resp_valid = '0;
    if (state == S_REQ)  req_ready[grant]  = m_req_ready;
    if (state == S_WAIT) resp_valid[grant] = m_resp_valid;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state  <= S_IDLE;
      grant  <= '0;
      rr_ptr <= '0;
    end else begin
      case (state)
        S_IDLE: if (pick_valid) begin
          grant <= pick;
          state <= S_REQ;
        end
        S_REQ:  if (m_req_ready) state <= S_WAIT;
        S_WAIT: if (m_resp_valid) begin
          rr_ptr <= PW'((int'(grant) + 1) % NUM_PORTS);      // the next search starts after us
          state  <= S_IDLE;
        end
        default: state <= S_IDLE;
      endcase
    end
  end
endmodule
```

Round-robin guarantees that every port is served within 8 transactions, so no core can starve another. Because the response data is a shared bus (`resp_rdata`) and only the granted port sees `resp_valid`, the multiplexing cost is on the request side only.

Handling one transaction at a time also gives Ember a simple **ordering** property: memory operations from all cores are performed at DRAM in the single order in which the arbiter grants them. That is what makes the atomic unit atomic.

## 29.7 The atomic unit

`ATOMADD rd, rs1, rs2` adds `rs2` to the word at address `rs1` and returns the old value. Doing this in the core would need a lock on the memory path; doing it *next to memory*, after the arbiter, needs none, because the arbiter will not grant another request until this one finishes. The atomic unit sits between the arbiter and the wrapper. Reads and writes pass straight through. An `ATOMADD` becomes four steps:

1. read the line that contains the word;
2. keep the old word and compute old + addend;
3. write that one word back (byte enables for its 4 bytes only);
4. when the write is acknowledged, return the old value.

```mermaid
sequenceDiagram
    participant L as LSU (core 0)
    participant D as D-cache
    participant A as Arbiter
    participant U as Atomic unit
    participant W as Wrapper / DRAM
    L->>D: ATOMADD addr, 1 (lane 0)
    D->>D: hit? clear valid bit
    D->>A: MEM_ATOMADD addr, 1
    A->>U: granted (other ports wait)
    U->>W: READ line(addr)
    W-->>U: line, old = 100
    U->>W: WRITE word = 101
    W-->>U: write done
    U-->>A: old value 100
    A-->>D: response
    D-->>L: lane 0 gets 100
    L->>D: ATOMADD addr, 1 (lane 1)
```

*Figure 29.6: One lane of an `ATOMADD`. The arbiter is busy for the whole read-modify-write, so no other request can reach memory between the read and the write.*

```systemverilog
// ember_atomic_unit.sv: between the arbiter and the memory controller.
//   MEM_READ and MEM_WRITE pass straight through. MEM_ATOMADD becomes: read the line, add,
//   write the word back, return the old value. All traffic passes here one transaction at a
//   time, so nothing can touch memory between the read and the write: the update is atomic.
module ember_atomic_unit
  import ember_pkg::*;
(
  input  logic                  clk,
  input  logic                  rst_n,
  // from ember_mem_arbiter
  input  logic                  up_req_valid,
  output logic                  up_req_ready,
  input  mem_cmd_t              up_req_cmd,
  input  logic [31:0]           up_req_addr,
  input  logic [LINE_BITS-1:0]  up_req_wdata,
  input  logic [LINE_BYTES-1:0] up_req_wstrb,
  output logic                  up_resp_valid,
  output logic [LINE_BITS-1:0]  up_resp_rdata,
  // to ember_mem_ctrl_wrapper (MEM_READ and MEM_WRITE only)
  output logic                  dn_req_valid,
  input  logic                  dn_req_ready,
  output mem_cmd_t              dn_req_cmd,
  output logic [31:0]           dn_req_addr,
  output logic [LINE_BITS-1:0]  dn_req_wdata,
  output logic [LINE_BYTES-1:0] dn_req_wstrb,
  input  logic                  dn_resp_valid,
  input  logic [LINE_BITS-1:0]  dn_resp_rdata
);
  typedef enum logic [2:0] { S_IDLE, S_PASS_WAIT, S_RD_REQ, S_RD_WAIT, S_WR_REQ, S_WR_WAIT } state_t;
  state_t state;

  logic [31:0] q_addr, q_addend, q_old;
  logic [3:0]  q_word;
  logic        is_atomic;

  assign is_atomic = (up_req_cmd == MEM_ATOMADD);
  assign q_word    = q_addr[5:2];

  always_comb begin
    up_req_ready  = 1'b0;
    up_resp_valid = 1'b0;
    up_resp_rdata = dn_resp_rdata;
    dn_req_valid  = 1'b0;
    dn_req_cmd    = up_req_cmd;
    dn_req_addr   = up_req_addr;
    dn_req_wdata  = up_req_wdata;
    dn_req_wstrb  = up_req_wstrb;
    case (state)
      S_IDLE: begin
        if (is_atomic) begin
          up_req_ready = 1'b1;                    // we run the atomic ourselves
        end else begin
          dn_req_valid = up_req_valid;            // reads and writes pass through
          up_req_ready = dn_req_ready;
        end
      end
      S_PASS_WAIT: up_resp_valid = dn_resp_valid;
      S_RD_REQ: begin                             // 1. read the line that holds the word
        dn_req_valid = 1'b1;
        dn_req_cmd   = MEM_READ;
        dn_req_addr  = {q_addr[31:6], 6'd0};
      end
      S_WR_REQ: begin                             // 3. write old + addend into that word only
        dn_req_valid = 1'b1;
        dn_req_cmd   = MEM_WRITE;
        dn_req_addr  = {q_addr[31:6], 6'd0};
        dn_req_wdata = '0;
        dn_req_wdata[q_word*32 +: 32] = q_old + q_addend;
        dn_req_wstrb = '0;
        dn_req_wstrb[q_word*4 +: 4]   = 4'hF;
      end
      S_WR_WAIT: begin                            // 4. when the write is done, return the old value
        up_resp_valid = dn_resp_valid;
        up_resp_rdata = {{(LINE_BITS-32){1'b0}}, q_old};
      end
      default: ;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state <= S_IDLE;
    end else begin
      case (state)
        S_IDLE: if (up_req_valid) begin
          if (is_atomic) begin
            q_addr   <= up_req_addr;
            q_addend <= up_req_wdata[31:0];
            state    <= S_RD_REQ;
          end else if (dn_req_ready) begin
            state    <= S_PASS_WAIT;
          end
        end
        S_PASS_WAIT: if (dn_resp_valid) state <= S_IDLE;
        S_RD_REQ:    if (dn_req_ready)  state <= S_RD_WAIT;
        S_RD_WAIT:   if (dn_resp_valid) begin     // 2. keep the old value
          q_old <= dn_resp_rdata[q_word*32 +: 32];
          state <= S_WR_REQ;
        end
        S_WR_REQ:    if (dn_req_ready)  state <= S_WR_WAIT;
        S_WR_WAIT:   if (dn_resp_valid) state <= S_IDLE;
        default:     state <= S_IDLE;
      endcase
    end
  end
endmodule
```

Because the LSU sends the lanes of a warp one at a time in lane order, the results are deterministic. If all 8 lanes of a warp add 1 to a counter that holds 100, lane 0 gets 100, lane 1 gets 101, and so on to lane 7, which gets 107; the counter ends at 108. Atomics from different cores interleave at the granularity of single lanes, in arbiter order.

This design is slow (two DRAM transactions per lane, eight lanes in sequence) but correct and tiny. Real GPUs execute atomics in ALUs attached to the L2 cache slices, so the read-modify-write happens in SRAM rather than DRAM ([Chapter 16](16-synchronization-and-consistency.md)).

## 29.8 The memory controller wrapper

DRAM controllers are not something to write for a first GPU. DDR3 needs calibration of read timing, refresh, bank management and a physical layer with careful timing constraints; FPGA vendors supply all of this as a generated IP core. Ember uses that IP and wraps it.

Vendor DDR controller IPs typically offer two kinds of user interface:

- A **native user interface**: a command port (command, address, enable, ready), a write-data port (data, byte mask, end-of-burst, enable, ready), a read-data port (data, valid, end-of-burst) and a "calibration complete" output. It runs on the controller's own **user-interface clock**, which is derived from the DRAM clock (for example a quarter of it with a 4:1 ratio). The data width is the DRAM data width × 2 (double data rate) × the clock ratio: 16 × 2 × 4 = 128 bits for the Arty board's 16-bit DDR3.
- An **AXI4 slave** port built on top of the native interface.

The exact signal names differ between vendors and tool versions, so we do not depend on them. Ember's wrapper turns line requests into **AXI4** bursts, and the DDR IP is generated with its AXI4 slave option. This costs a little latency, but it lets the host and Ember share DRAM through a standard AXI interconnect, which also handles the clock-domain crossing to the DDR controller's user-interface clock ([Chapter 30](30-assembling-the-chip.md)). It also lets Chapter 32's testbench replace the DDR controller with an AXI memory model.

The wrapper's job is mechanical: a 64-byte line is 4 beats of 128 bits, so a read is one INCR burst with `ARLEN = 3` and `ARSIZE = 4` (16 bytes per beat), and a write is one INCR burst of 4 beats with byte strobes. One AXI rule shapes the write path: a master must not wait for `AWREADY` before asserting `WVALID`, because a slave is allowed to wait for write data before accepting the address. The wrapper therefore offers the address and the first data beat together and tracks the two channels separately.

```systemverilog
// ember_mem_ctrl_wrapper.sv: line reads and writes -> AXI4 bursts toward the DRAM controller
//   (on the Arty board: the vendor DDR3 controller IP, generated with an AXI4 slave port).
module ember_mem_ctrl_wrapper
  import ember_pkg::*;
#(
  parameter int AXI_DW  = 128,                   // AXI data width in bits
  parameter int AXI_IDW = 4                      // AXI ID width
)(
  input  logic                  clk,
  input  logic                  rst_n,
  // line requests from ember_atomic_unit
  input  logic                  req_valid,
  output logic                  req_ready,
  input  mem_cmd_t              req_cmd,         // MEM_READ or MEM_WRITE
  input  logic [31:0]           req_addr,        // the low 6 bits are ignored
  input  logic [LINE_BITS-1:0]  req_wdata,
  input  logic [LINE_BYTES-1:0] req_wstrb,
  output logic                  resp_valid,      // read data, or write acknowledged
  output logic [LINE_BITS-1:0]  resp_rdata,
  // AXI4 master: write address
  output logic [AXI_IDW-1:0]    m_axi_awid,
  output logic [31:0]           m_axi_awaddr,
  output logic [7:0]            m_axi_awlen,
  output logic [2:0]            m_axi_awsize,
  output logic [1:0]            m_axi_awburst,
  output logic                  m_axi_awlock,
  output logic [3:0]            m_axi_awcache,
  output logic [2:0]            m_axi_awprot,
  output logic                  m_axi_awvalid,
  input  logic                  m_axi_awready,
  // write data
  output logic [AXI_DW-1:0]     m_axi_wdata,
  output logic [AXI_DW/8-1:0]   m_axi_wstrb,
  output logic                  m_axi_wlast,
  output logic                  m_axi_wvalid,
  input  logic                  m_axi_wready,
  // write response
  input  logic [AXI_IDW-1:0]    m_axi_bid,
  input  logic [1:0]            m_axi_bresp,
  input  logic                  m_axi_bvalid,
  output logic                  m_axi_bready,
  // read address
  output logic [AXI_IDW-1:0]    m_axi_arid,
  output logic [31:0]           m_axi_araddr,
  output logic [7:0]            m_axi_arlen,
  output logic [2:0]            m_axi_arsize,
  output logic [1:0]            m_axi_arburst,
  output logic                  m_axi_arlock,
  output logic [3:0]            m_axi_arcache,
  output logic [2:0]            m_axi_arprot,
  output logic                  m_axi_arvalid,
  input  logic                  m_axi_arready,
  // read data
  input  logic [AXI_IDW-1:0]    m_axi_rid,
  input  logic [AXI_DW-1:0]     m_axi_rdata,
  input  logic [1:0]            m_axi_rresp,
  input  logic                  m_axi_rlast,
  input  logic                  m_axi_rvalid,
  output logic                  m_axi_rready
);
  localparam int BEATS  = LINE_BITS / AXI_DW;                // 4 beats of 16 bytes
  localparam int BEAT_W = (BEATS > 1) ? $clog2(BEATS) : 1;
  localparam int SB     = AXI_DW / 8;                         // strobe bits per beat

  typedef enum logic [1:0] { S_IDLE, S_AR, S_R, S_WR } state_t;
  state_t state;
  logic   in_b;                                               // waiting for the write response

  logic [31:0]           q_addr;
  logic [LINE_BITS-1:0]  q_wdata, rbuf;
  logic [LINE_BYTES-1:0] q_wstrb;
  logic [BEAT_W-1:0]     beat;
  logic                  aw_done, w_done, aw_fire, w_fire;

  // fixed attributes: one INCR burst of full-width beats per line
  assign m_axi_awid    = '0;
  assign m_axi_arid    = '0;
  assign m_axi_awlen   = 8'(BEATS - 1);
  assign m_axi_arlen   = 8'(BEATS - 1);
  assign m_axi_awsize  = 3'($clog2(SB));
  assign m_axi_arsize  = 3'($clog2(SB));
  assign m_axi_awburst = 2'b01;                               // INCR
  assign m_axi_arburst = 2'b01;
  assign m_axi_awlock  = 1'b0;
  assign m_axi_arlock  = 1'b0;
  assign m_axi_awcache = 4'b0011;                             // normal, non-cacheable, bufferable
  assign m_axi_arcache = 4'b0011;
  assign m_axi_awprot  = 3'b000;
  assign m_axi_arprot  = 3'b000;

  assign m_axi_araddr  = q_addr;
  assign m_axi_arvalid = (state == S_AR);
  assign m_axi_rready  = (state == S_R);

  // AW and W are offered together (AXI forbids waiting for AWREADY before WVALID)
  assign m_axi_awaddr  = q_addr;
  assign m_axi_awvalid = (state == S_WR) && !in_b && !aw_done;
  assign m_axi_wvalid  = (state == S_WR) && !in_b && !w_done;
  assign m_axi_wdata   = q_wdata[beat*AXI_DW +: AXI_DW];
  assign m_axi_wstrb   = q_wstrb[beat*SB +: SB];
  assign m_axi_wlast   = (beat == BEAT_W'(BEATS - 1));
  assign m_axi_bready  = (state == S_WR) && in_b;
  assign aw_fire       = m_axi_awvalid && m_axi_awready;
  assign w_fire        = m_axi_wvalid && m_axi_wready;

  assign req_ready  = (state == S_IDLE);
  assign resp_valid = ((state == S_R) && m_axi_rvalid && m_axi_rlast) ||
                      ((state == S_WR) && in_b && m_axi_bvalid);
  // the last beat goes out together with the beats already collected
  always_comb begin
    resp_rdata = rbuf;
    resp_rdata[beat*AXI_DW +: AXI_DW] = m_axi_rdata;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state <= S_IDLE;
      in_b  <= 1'b0;
    end else begin
      case (state)
        S_IDLE: if (req_valid) begin
          q_addr  <= {req_addr[31:6], 6'd0};
          q_wdata <= req_wdata;
          q_wstrb <= req_wstrb;
          beat    <= '0;
          aw_done <= 1'b0;
          w_done  <= 1'b0;
          in_b    <= 1'b0;
          state   <= (req_cmd == MEM_WRITE) ? S_WR : S_AR;
        end
        S_AR: if (m_axi_arready) state <= S_R;
        S_R:  if (m_axi_rvalid) begin
          rbuf[beat*AXI_DW +: AXI_DW] <= m_axi_rdata;
          beat <= beat + 1'b1;
          if (m_axi_rlast) state <= S_IDLE;
        end
        S_WR: begin
          if (!in_b) begin
            if (aw_fire) aw_done <= 1'b1;
            if (w_fire) begin
              beat <= beat + 1'b1;
              if (m_axi_wlast) w_done <= 1'b1;
            end
            // both the address and the last data beat accepted: wait for the response
            if ((aw_done || aw_fire) && (w_done || (w_fire && m_axi_wlast))) in_b <= 1'b1;
          end else if (m_axi_bvalid) begin
            in_b  <= 1'b0;
            state <= S_IDLE;
          end
        end
        default: state <= S_IDLE;
      endcase
    end
  end
endmodule
```

The wrapper ignores `RRESP` and `BRESP`. In v1 a DRAM error (for example an address outside the 256 MiB that the interconnect decodes) is not reported; a kernel that reads such an address gets whatever the interconnect returns. Reporting it as a new ERROR_CODE would be an easy extension.

## 29.9 Ordering and visibility

The memory model of Chapter 27 (Section 27.5) follows directly from the structure built in this chapter. Table 29.3 connects each rule to the hardware that guarantees it.

| Rule (Chapter 27) | Why the hardware guarantees it |
|---|---|
| L1s invalidated at each launch; host data written before START is visible | `kernel_start` clears every valid bit of every I-cache and D-cache |
| plain stores of one core may be invisible to plain loads of another core | the other core's D-cache may hold a stale valid copy; there is no coherence protocol |
| atomics are seen in one order by all cores | they bypass the L1 and are serialized by the single arbiter |
| within a workgroup, stores are visible to other warps after `BAR` | one LSU per core runs memory instructions one at a time in issue order; a store hit updates the L1, and DRAM is updated before the store completes |
| after the kernel, results are in DRAM | write-through: every store reached DRAM before the core reported done |
| code must not change while a kernel runs | the I-cache never sees stores |

*Table 29.3: Ember's memory rules and their hardware reasons.*

The fourth row deserves a closer look. A warp's `STW` makes the LSU busy until the write has been acknowledged by DRAM. The warp may continue to its `BAR` meanwhile, because `BAR` does not use the LSU. But any load by any warp of the core must wait for the LSU to become free, so it is performed after the store. The barrier adds the other half: the reading warp does not issue its load until the writing warp has reached the barrier, which is after it issued the store.

## 29.10 Latency and bandwidth

Counting cycles from the RTL gives the latencies of the fast cases (cycle 0 is the issue of the instruction):

| Access | Register written in cycle | Path |
|---|---|---|
| ALU instruction (for comparison) | 3 | I, R, X, W |
| `LDW`, one line, L1 hit | 5 | X → LSU request → cache LOOKUP → LSU result → W |
| `LDW`, two lines, both hit | 7 | two cycles per extra line |
| `LDS`, no bank conflict | 6 | X → LSU request → IDLE, PASS, DONE → W |
| `LDS`, *k* passes | 5 + *k* | one cycle per extra pass |
| `LDW`, L1 miss | 5 + miss time | plus arbiter, atomic unit, wrapper, AXI interconnect and DDR3 controller |

*Table 29.4: Load latencies from the RTL, assuming the write port is free when the result is ready.*

The miss time depends on the DDR3 controller IP and the interconnect and has to be measured; Chapter 32 does that with the CYCLES register. What we can say from the structure alone is how bandwidth depends on it. The memory path handles one 64-byte transaction at a time, so if one transaction takes *T* cycles from grant to response, the whole chip gets at most

$$\text{bandwidth} = \frac{64\ \text{B} \times 100\ \text{MHz}}{T} = \frac{6.4\ \text{GB/s}}{T}.$$

For example, if a line read took 30 cycles, the chip would get about 213 MB/s, far below the roughly 1.3 GB/s that the board's DDR3 can deliver. Reaching the DRAM's bandwidth would need several transactions in flight at once: a wrapper that keeps several AXI bursts outstanding, an arbiter that grants a new request before the previous one has answered, and non-blocking caches with miss status holding registers ([Chapter 12](12-shared-memory-and-caches.md)). That is the first upgrade to consider after v1 works, and [Chapter 33](33-toward-silicon.md) returns to it.

## Key Takeaways

- Banked shared memory gives a warp one-cycle access when its lanes hit different banks; conflicts cost one extra pass per extra distinct word in a bank, and repeated words are broadcast for free.
- Coalescing reduces 8 lane addresses to one request per distinct 64-byte line; the lowest pending lane picks the next line.
- A direct-mapped L1 is a valid-bit array, a tag RAM, a data RAM and a four-state controller; write-through with no write-allocate keeps it simple and DRAM always current.
- One arbiter and one transaction at a time give a single global order of memory operations, which makes an atomic unit next to memory correct without any locks.
- Wrapping the vendor DDR controller behind AXI4 avoids depending on vendor-specific signal names and lets the host share DRAM through a standard interconnect.
- The price of simplicity is bandwidth: with one outstanding 64-byte transaction, chip bandwidth is 6.4 GB/s divided by the transaction time in cycles.

## Check Your Understanding

1. A warp executes `LDS` where lane *i* reads word 4*i* + (*i* mod 2). How many passes does it need?

<details>
<summary>Answer</summary>

The word indices are 0, 5, 8, 13, 16, 21, 24, 29. Their banks (index mod 8) are 0, 5, 0, 5, 0, 5, 0, 5. Bank 0 must deliver 4 distinct words (0, 8, 16, 24) and bank 5 four (5, 13, 21, 29), so the access needs 4 passes.

</details>

2. A warp's `LDW` has lane addresses 0x1000, 0x1004, 0x1040, 0x1044, 0x1000, 0x1080, 0x1084, 0x1048 (lanes 0 to 7). Which requests does the LSU send, and in which order?

<details>
<summary>Answer</summary>

Lane 0 picks line 0x1000: lanes 0, 1 and 4. Then the lowest pending lane is 2, line 0x1040: lanes 2, 3 and 7. Then lane 5, line 0x1080: lanes 5 and 6. Three requests, in the order 0x1000, 0x1040, 0x1080.

</details>

3. Why does the D-cache clear the valid bit when an `ATOMADD` hits, instead of updating the cached word with the new value?

<details>
<summary>Answer</summary>

The cache does not know the new value: the addition happens in the atomic unit next to memory, and by the time the response comes back, other cores' atomics may have changed the word again. Invalidating the line guarantees that the next load from this core fetches the current value from DRAM.

</details>

4. Explain why `ATOMADD` is atomic across cores even though the atomic unit performs a separate read and a separate write.

<details>
<summary>Answer</summary>

All memory requests from all cores pass through the single arbiter, which grants one transaction at a time and does not grant another until the current one has responded. The atomic unit's read and write are both part of one granted transaction, so no other request can reach DRAM between them.

</details>

5. Suppose a cache-line transaction takes 40 cycles from grant to response. What is the maximum DRAM bandwidth of the whole chip? What would you change first to improve it?

<details>
<summary>Answer</summary>

6.4 GB/s / 40 = 160 MB/s. The main limit is one transaction in flight; allowing several outstanding transactions (in the wrapper, arbiter and caches) would raise it toward the DRAM's limit.

</details>

## Further Reading

- John L. Hennessy and David A. Patterson, *Computer Architecture: A Quantitative Approach*, 6th ed., Morgan Kaufmann, 2017. Cache organization, write policies and memory hierarchy design.
- Bruce Jacob, Spencer W. Ng and David T. Wang, *Memory Systems: Cache, DRAM, Disk*, Morgan Kaufmann, 2007. DRAM organization and controllers in depth.
- Arm, *AMBA AXI and ACE Protocol Specification* (document IHI 0022). The definitive description of the AXI4 and AXI4-Lite handshakes used by the wrapper and the host interface.
- Tor M. Aamodt, Wilson Wai Lun Fung and Timothy G. Rogers, *General-Purpose Graphics Processor Architectures*, Morgan & Claypool, 2018. GPU memory systems, coalescing and atomics.

---

[← Previous: Building the Compute Core in RTL](28-compute-core-rtl.md) · [Index](README.md) · [Next: Assembling the Chip →](30-assembling-the-chip.md)
