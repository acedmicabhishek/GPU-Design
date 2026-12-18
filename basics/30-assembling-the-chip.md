# Chapter 30: Assembling the Chip

> **Part VII: Designing Our Own GPU** · [← Previous: Building the Memory Subsystem in RTL](29-memory-subsystem-rtl.md) · [Index](README.md) · [Next: Software for Our GPU →](31-software-for-our-gpu.md)

Chapters 28 and 29 built a compute core and a memory system. This chapter adds the last three pieces of RTL and puts everything together: the host interface that holds Ember's control registers, the dispatcher that hands workgroups to cores, and the top-level module `ember_top` with its clock and reset logic. We then follow one kernel launch from the host's first register write to the final DONE, and finish by placing `ember_top` into a complete FPGA system on the Arty A7-100T board, with its DDR3 controller, host bridge, clocks and timing constraints. After this chapter, the hardware is complete; [Chapter 31](31-software-for-our-gpu.md) gives it software and [Chapter 32](32-verification-and-fpga.md) tests it.

**What you'll learn**

- How a small AXI4-Lite slave implements a register map with side effects (START, SOFT_RESET, sticky status, a cycle counter).
- How a dispatcher distributes workgroups to cores and decides when a grid is done, including after an error.
- Why resets are asserted asynchronously and released synchronously, and how a soft reset domain sits inside the hard one.
- How the top level is parameterized so that the number of cores is one constant.
- What an FPGA system around a GPU needs: a DRAM controller, a host bridge, an interconnect with clock-domain crossing, clocks and constraints.

---

## 30.1 The top level

Figure 30.1 shows every module of Ember and every bus between them. The host side is on the left: an AXI4-Lite slave port (`s_axil_`) for the registers and an interrupt output. The DRAM side is on the right: one AXI4 master port (`m_axi_`). Between them sit the host interface, the dispatcher, four cores and the shared memory path of Chapter 29.

![Figure 30.1: ember_top](images/ch30-ember-top.svg)

*Figure 30.1: `ember_top`. The host interface holds the registers; the dispatcher launches workgroups on the cores; each core's I-cache and D-cache are ports of the memory arbiter, whose single output goes through the atomic unit and the AXI4 wrapper to the DDR3 controller outside the chip boundary. The reset synchronizer produces the two reset domains of Section 30.4.*

Everything inside `ember_top` runs on one clock. That is a deliberate simplification: clock-domain crossings are a common source of subtle bugs, so Ember leaves them to standard infrastructure outside the GPU (Section 30.7).

## 30.2 The host interface

`ember_host_if` is an AXI4-Lite slave with the nine registers of Chapter 27 (Section 27.9). AXI4-Lite is the register-access subset of AXI: single 32-bit transfers, no bursts, five channels (write address, write data, write response, read address, read data), each with a valid/ready handshake ([Chapter 22](22-host-interface-and-software-stack.md) discusses host interfaces in general).

| Offset | Name | Access | Behavior in the RTL |
|---|---|---|---|
| 0x00 | CTRL | W | bit 0 START: launch if not busy. bit 1 SOFT_RESET: reset the GPU and the registers; wins over START. Reads 0. |
| 0x04 | STATUS | R | bit 0 BUSY, bit 1 DONE, bit 2 ERROR. DONE and ERROR are never both 1; both stay set until the next START or SOFT_RESET. |
| 0x08 | KERNEL_PC | RW | address of the first instruction; must be a multiple of 4 |
| 0x0C | ARGS_PTR | RW | returned by `S2R rd, %args` |
| 0x10 | NUM_WG | RW | number of workgroups; must be at least 1 |
| 0x14 | WG_SIZE | RW | threads per workgroup: 8, 16, …, 64 |
| 0x18 | CYCLES | R | clock cycles from START until DONE or ERROR |
| 0x1C | ERROR_CODE | R | 0 none, 1 SIMT stack overflow, 2 illegal instruction, 3 misaligned access, 4 bad launch |
| 0x20 | CONFIG | R | 0x01080804: version 1, 8 warps per core, 8 lanes per warp, 4 cores |

*Table 30.1: Ember's registers as implemented. Writes to KERNEL_PC, ARGS_PTR, NUM_WG and WG_SIZE are ignored while BUSY is 1.*

Several behaviors in Table 30.1 are decisions that Chapter 27 leaves open, made here so that the RTL and the reference simulator of [Chapter 31](31-software-for-our-gpu.md) agree:

- **Launch checks.** START with WG_SIZE outside 8–64 or not a multiple of 8, NUM_WG = 0 or a misaligned KERNEL_PC does not launch anything; ERROR is set at once with ERROR_CODE 4.
- **Errors end a launch.** When a core reports an error, the dispatcher stops handing out workgroups, waits until all cores are idle, and reports. STATUS then shows ERROR = 1 and DONE = 0.
- **SOFT_RESET clears everything.** It resets the dispatcher, the cores, the arbiter and the atomic unit (Section 30.4) and sets STATUS, ERROR_CODE, CYCLES and the four launch registers back to 0.
- **The interrupt is a level.** `irq_done` is 1 while DONE or ERROR is set; the next START or SOFT_RESET clears it.
- **No error responses.** Every AXI response is OKAY. Writes to read-only or unused offsets are ignored; reads of unused offsets return 0.

```systemverilog
// ember_host_if.sv: AXI4-Lite slave holding Ember's control registers (Chapter 27 register map)
module ember_host_if
  import ember_pkg::*;
(
  input  logic        clk,
  input  logic        rst_n,
  // AXI4-Lite slave
  input  logic [31:0] s_axil_awaddr,
  input  logic [2:0]  s_axil_awprot,
  input  logic        s_axil_awvalid,
  output logic        s_axil_awready,
  input  logic [31:0] s_axil_wdata,
  input  logic [3:0]  s_axil_wstrb,
  input  logic        s_axil_wvalid,
  output logic        s_axil_wready,
  output logic [1:0]  s_axil_bresp,
  output logic        s_axil_bvalid,
  input  logic        s_axil_bready,
  input  logic [31:0] s_axil_araddr,
  input  logic [2:0]  s_axil_arprot,
  input  logic        s_axil_arvalid,
  output logic        s_axil_arready,
  output logic [31:0] s_axil_rdata,
  output logic [1:0]  s_axil_rresp,
  output logic        s_axil_rvalid,
  input  logic        s_axil_rready,
  // to and from the dispatcher
  output logic        start,            // pulse: launch the grid described below
  output logic        soft_reset,       // pulse: reset cores, dispatcher and memory path
  output logic [31:0] kernel_pc,
  output logic [31:0] args_ptr,
  output logic [31:0] num_wg,
  output logic [6:0]  wg_size,
  input  logic        disp_done,        // pulse: grid finished, or stopped by an error
  input  logic        disp_error,       // valid with disp_done
  input  err_t        disp_error_code,
  output logic        irq_done          // level: high while STATUS.DONE or STATUS.ERROR is set
);
  localparam logic [7:0] A_CTRL = 8'h00, A_STATUS = 8'h04, A_KERNEL_PC = 8'h08, A_ARGS_PTR = 8'h0C,
                         A_NUM_WG = 8'h10, A_WG_SIZE = 8'h14, A_CYCLES = 8'h18, A_ERROR_CODE = 8'h1C,
                         A_CONFIG = 8'h20;

  logic        busy, done, err;
  err_t        err_code;
  logic [31:0] cycles, wg_size_r, config_word;
  logic        wr_fire, cfg_ok;
  logic [7:0]  waddr;

  assign config_word = {8'(VERSION), 8'(NUM_WARPS), 8'(WARP_SIZE), 8'(NUM_CORES)};
  assign wg_size     = wg_size_r[6:0];
  assign irq_done    = done || err;

  // launch check (ERROR 4): WG_SIZE in 8..64 and a multiple of 8, NUM_WG >= 1, KERNEL_PC aligned
  assign cfg_ok = (wg_size_r >= 32'd8) && (wg_size_r <= 32'd64) && (wg_size_r[2:0] == 3'd0) &&
                  (num_wg != 32'd0) && (kernel_pc[1:0] == 2'b00);

  function automatic logic [31:0] merge(input logic [31:0] old, input logic [31:0] data,
                                        input logic [3:0] strb);
    logic [31:0] r;
    r = old;
    for (int i = 0; i < 4; i++) if (strb[i]) r[i*8 +: 8] = data[i*8 +: 8];
    return r;
  endfunction

  // ---------------- write channel: accept AW and W together, answer on B ----------------
  assign s_axil_awready = s_axil_awvalid && s_axil_wvalid && !s_axil_bvalid;
  assign s_axil_wready  = s_axil_awready;
  assign wr_fire        = s_axil_awready;
  assign waddr          = s_axil_awaddr[7:0];
  assign s_axil_bresp   = 2'b00;                              // OKAY

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      s_axil_bvalid <= 1'b0;
      start         <= 1'b0;
      soft_reset    <= 1'b0;
      busy          <= 1'b0;
      done          <= 1'b0;
      err           <= 1'b0;
      err_code      <= ERR_NONE;
      kernel_pc     <= '0;
      args_ptr      <= '0;
      num_wg        <= '0;
      wg_size_r     <= '0;
      cycles        <= '0;
    end else begin
      start      <= 1'b0;
      soft_reset <= 1'b0;
      if (s_axil_bvalid && s_axil_bready) s_axil_bvalid <= 1'b0;
      if (busy) cycles <= cycles + 32'd1;

      if (disp_done && busy) begin                            // the grid has ended
        busy     <= 1'b0;
        done     <= !disp_error;                              // DONE and ERROR never both set
        err      <= disp_error;
        err_code <= disp_error ? disp_error_code : ERR_NONE;
      end

      if (wr_fire) begin
        s_axil_bvalid <= 1'b1;
        case (waddr)
          A_CTRL: if (s_axil_wstrb[0]) begin
            if (s_axil_wdata[1]) begin                        // SOFT_RESET (wins over START)
              soft_reset <= 1'b1;
              busy       <= 1'b0;
              done       <= 1'b0;
              err        <= 1'b0;
              err_code   <= ERR_NONE;
              cycles     <= '0;
              kernel_pc  <= '0;                               // every register back to 0
              args_ptr   <= '0;
              num_wg     <= '0;
              wg_size_r  <= '0;
            end else if (s_axil_wdata[0] && !busy) begin      // START (ignored while busy)
              done     <= 1'b0;
              err      <= 1'b0;
              err_code <= ERR_NONE;
              cycles   <= '0;
              if (cfg_ok) begin
                start <= 1'b1;
                busy  <= 1'b1;
              end else begin                                  // bad configuration: report at once
                err      <= 1'b1;
                err_code <= ERR_LAUNCH;
              end
            end
          end
          A_KERNEL_PC: if (!busy) kernel_pc <= merge(kernel_pc, s_axil_wdata, s_axil_wstrb);
          A_ARGS_PTR:  if (!busy) args_ptr  <= merge(args_ptr,  s_axil_wdata, s_axil_wstrb);
          A_NUM_WG:    if (!busy) num_wg    <= merge(num_wg,    s_axil_wdata, s_axil_wstrb);
          A_WG_SIZE:   if (!busy) wg_size_r <= merge(wg_size_r, s_axil_wdata, s_axil_wstrb);
          default: ;                                          // read-only or unused: ignored
        endcase
      end
    end
  end

  // ---------------- read channel ----------------
  assign s_axil_arready = !s_axil_rvalid;
  assign s_axil_rresp   = 2'b00;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      s_axil_rvalid <= 1'b0;
      s_axil_rdata  <= '0;
    end else begin
      if (s_axil_rvalid && s_axil_rready) s_axil_rvalid <= 1'b0;
      if (s_axil_arvalid && s_axil_arready) begin
        s_axil_rvalid <= 1'b1;
        case (s_axil_araddr[7:0])
          A_STATUS:     s_axil_rdata <= {29'd0, err, done, busy};
          A_KERNEL_PC:  s_axil_rdata <= kernel_pc;
          A_ARGS_PTR:   s_axil_rdata <= args_ptr;
          A_NUM_WG:     s_axil_rdata <= num_wg;
          A_WG_SIZE:    s_axil_rdata <= wg_size_r;
          A_CYCLES:     s_axil_rdata <= cycles;
          A_ERROR_CODE: s_axil_rdata <= 32'(err_code);
          A_CONFIG:     s_axil_rdata <= config_word;
          default:      s_axil_rdata <= 32'd0;                // CTRL is write-only: reads 0
        endcase
      end
    end
  end
endmodule
```

The write channel takes a small shortcut that AXI allows: the slave raises `AWREADY` and `WREADY` only when both the address and the data are valid, and only when no write response is still waiting. A master is not allowed to wait for `AWREADY` before presenting the data, so this never deadlocks, and the slave never has to store an address without its data. The read channel accepts an address whenever no read data is waiting and answers in the next cycle.

The registers are byte-writable through `WSTRB` (the `merge` function), which costs nothing and makes the slave behave correctly with masters that write single bytes.

## 30.3 The dispatcher

The dispatcher implements Chapter 27's rule exactly: on START, hand workgroups 0, 1, 2, … to idle cores, one workgroup per core at a time, and report DONE when all of them have finished.

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> FLUSH: start
    FLUSH --> RUN: kernel_start sent to every core
    RUN --> RUN: launch next workgroup on the lowest idle core
    RUN --> IDLE: all NUM_WG workgroups finished (done)
    RUN --> IDLE: error reported and every core idle (done with error)
```

*Figure 30.2: The dispatcher. FLUSH lasts one cycle; its `kernel_start` pulse invalidates every L1 cache and clears the cores' error state.*

```systemverilog
// ember_dispatcher.sv: hands workgroups 0..NUM_WG-1 to idle cores, one workgroup per core at a time
module ember_dispatcher
  import ember_pkg::*;
#(
  parameter int N = NUM_CORES
)(
  input  logic              clk,
  input  logic              rst_n,
  input  logic              start,            // pulse from ember_host_if (configuration checked)
  input  logic [31:0]       num_wg,
  output logic              busy,
  output logic              done,             // pulse: every workgroup finished, or an error stopped us
  output logic              error,            // valid with done
  output err_t              error_code,
  // cores
  output logic              kernel_start,     // pulse to every core: invalidate L1s, clear errors
  output logic [N-1:0]      launch,           // pulse to the chosen core
  output logic [31:0]       launch_wgid,
  input  logic [N-1:0]      core_idle,
  input  logic [N-1:0]      core_wg_done,
  input  logic [N-1:0]      core_error,       // valid with core_wg_done
  input  logic [N-1:0][2:0] core_error_code
);
  localparam int CW = (N > 1) ? $clog2(N) : 1;

  typedef enum logic [1:0] { S_IDLE, S_FLUSH, S_RUN } state_t;
  state_t state;

  logic [31:0]           next_wg;            // next workgroup to hand out
  logic [31:0]           finished;           // workgroups completed so far
  logic                  stop;               // an error was seen: hand out nothing more
  logic [$clog2(N+1)-1:0] n_done;            // cores finishing in this cycle
  logic                  pick_valid, err_seen;
  logic [CW-1:0]         pick;
  err_t                  err_seen_code;

  always_comb begin
    // lowest-numbered idle core gets the next workgroup
    pick_valid = 1'b0;
    pick       = '0;
    for (int c = N-1; c >= 0; c--) begin
      if (core_idle[c]) begin
        pick_valid = 1'b1;
        pick       = CW'(c);
      end
    end
    // count completions; find the lowest-numbered core reporting an error
    n_done        = '0;
    err_seen      = 1'b0;
    err_seen_code = ERR_NONE;
    for (int c = N-1; c >= 0; c--) begin
      n_done = n_done + core_wg_done[c];
      if (core_wg_done[c] && core_error[c]) begin
        err_seen      = 1'b1;
        err_seen_code = err_t'(core_error_code[c]);
      end
    end
  end

  assign busy         = (state != S_IDLE);
  assign kernel_start = (state == S_FLUSH);
  assign launch_wgid  = next_wg;

  always_comb begin
    launch = '0;
    if (state == S_RUN && !stop && !err_seen && pick_valid && next_wg < num_wg)
      launch[pick] = 1'b1;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state      <= S_IDLE;
      done       <= 1'b0;
      error      <= 1'b0;
      error_code <= ERR_NONE;
      stop       <= 1'b0;
      next_wg    <= '0;
      finished   <= '0;
    end else begin
      done <= 1'b0;
      case (state)
        S_IDLE: if (start) begin
          next_wg    <= '0;
          finished   <= '0;
          stop       <= 1'b0;
          error      <= 1'b0;
          error_code <= ERR_NONE;
          state      <= S_FLUSH;
        end
        S_FLUSH: state <= S_RUN;                     // kernel_start is high for this one cycle
        S_RUN: begin
          if (launch != '0) next_wg <= next_wg + 32'd1;
          finished <= finished + 32'(n_done);
          if (err_seen && !stop) begin
            stop       <= 1'b1;
            error      <= 1'b1;
            error_code <= err_seen_code;
          end
          if (stop || err_seen) begin
            if (core_idle == '1) begin               // after an error: wait until all cores drain
              done  <= 1'b1;
              state <= S_IDLE;
            end
          end else if (finished + 32'(n_done) == num_wg) begin
            done  <= 1'b1;
            state <= S_IDLE;
          end
        end
        default: state <= S_IDLE;
      endcase
    end
  end
endmodule
```

In RUN, each cycle can launch one workgroup: the lowest-numbered idle core receives workgroup `next_wg`. With four idle cores, the first four workgroups start in four consecutive cycles. The dispatcher counts finished workgroups rather than launched ones, because a grid is done only when the last workgroup has *finished*. Several cores may finish in the same cycle, so `n_done` adds them up.

Error handling follows the same "drain, then report" idea as the core. The first error stops further launches. Cores that are still running their workgroups finish them (Chapter 27 makes no promise about how far other warps get), and once every core is idle the dispatcher reports `done` with the error code. If a kernel never terminates (an infinite loop on another core, for example), the host's only way out is SOFT_RESET, which is why the runtime of Chapter 31 has a timeout.

## 30.4 Clocks and resets

### One clock

Ember has one clock input, `clk`, at 100 MHz. Every flip-flop in `ember_top` uses its rising edge.

### The reset synchronizer

The board's reset signal is **asynchronous**: a button can be pressed at any moment, unrelated to the clock. If a reset that is released close to a clock edge reaches thousands of flip-flops, some of them may see the release in this cycle and others in the next. Then some state machines leave reset one cycle earlier than the logic they talk to, which can put the design into a state that should be impossible. Worse, a flip-flop whose input changes too close to the edge can become **metastable**, taking an unpredictable time to settle ([Chapter 26](26-hardware-design-methodology.md)).

The standard cure is a **reset synchronizer**: two flip-flops in series whose asynchronous clear is driven by `rst_n` and whose data input is a constant 1. Reset is **asserted asynchronously**: the moment `rst_n` falls, both flip-flops clear and the synchronized reset `rst_sync_n` goes low, even if the clock is not running. Reset is **released synchronously**: after `rst_n` rises, the 1 has to travel through both flip-flops, so `rst_sync_n` rises exactly on a clock edge, two edges later. If the first flip-flop goes metastable on the release, the second gives it a full clock cycle to settle.

![Figure 30.3: Reset domains and the reset synchronizer](images/ch30-reset-domains.svg)

*Figure 30.3: Top: the two-flop synchronizer produces `rst_sync_n` for the host interface and the memory wrapper; one more flop, combined with SOFT_RESET, produces `gpu_rst_n` for the dispatcher, cores, arbiter and atomic unit. Bottom: `rst_n` falls between clock edges and the synchronized reset follows at once; after `rst_n` rises, `rst_sync_n` rises on the second clock edge; a one-cycle SOFT_RESET pulse also drives `gpu_rst_n` low.*

Inside the design every module then uses a plain **synchronous** reset (`if (!rst_n)` inside `always_ff @(posedge clk)`). On FPGAs synchronous resets are generally preferred for logic, because they do not need special timing analysis inside the design and let synthesis use the flip-flops' set/reset pins freely; only the synchronizer itself has an asynchronous clear.

### Two reset domains

SOFT_RESET must return the GPU to idle (for example after an error or a hung kernel) without disturbing the host's access to the GPU. So `ember_top` has two reset domains:

- **`rst_sync_n`**, the board reset, resets everything, including the host interface (so the host can still read STATUS and write CTRL during a soft reset) and the memory controller wrapper.
- **`gpu_rst_n`** is low during a board reset *and* for one cycle after a SOFT_RESET write. It resets the dispatcher, the cores, the arbiter and the atomic unit.

The wrapper is deliberately outside the soft reset domain. An AXI burst that has started must finish: if the wrapper were reset in the middle of a write burst, the DDR controller would wait forever for the remaining beats. Leaving it alone lets the burst complete. Its response then arrives at an atomic unit that has been reset to IDLE, which ignores responses it did not ask for, and no new request can reach the wrapper until it has finished the old one.

`gpu_rst_n` comes from a flip-flop, not from a gate, so it is glitch-free and changes only on clock edges. Its delay of one extra cycle after a board reset does no harm, because the host cannot have written START by then.

## 30.5 ember_top

The top-level module is mostly wiring. Its ports are fixed by the specification, because Chapter 32's testbench connects to them: `clk`, `rst_n`, the AXI4-Lite slave with prefix `s_axil_`, the AXI4 master with prefix `m_axi_`, and `irq_done`. The AXI signal names follow the usual lower-case AXI convention, which is also what common open-source AXI verification models expect.

```systemverilog
// ember_top.sv: the Ember GPU. Host interface, dispatcher, NUM_CORES cores, memory path.
module ember_top
  import ember_pkg::*;
#(
  parameter int AXI_DW  = 128,                 // data width of the DRAM-side AXI4 port
  parameter int AXI_IDW = 4
)(
  input  logic                clk,
  input  logic                rst_n,           // asynchronous, active low; synchronized below
  // ---------------- AXI4-Lite slave: control registers ----------------
  input  logic [31:0]         s_axil_awaddr,
  input  logic [2:0]          s_axil_awprot,
  input  logic                s_axil_awvalid,
  output logic                s_axil_awready,
  input  logic [31:0]         s_axil_wdata,
  input  logic [3:0]          s_axil_wstrb,
  input  logic                s_axil_wvalid,
  output logic                s_axil_wready,
  output logic [1:0]          s_axil_bresp,
  output logic                s_axil_bvalid,
  input  logic                s_axil_bready,
  input  logic [31:0]         s_axil_araddr,
  input  logic [2:0]          s_axil_arprot,
  input  logic                s_axil_arvalid,
  output logic                s_axil_arready,
  output logic [31:0]         s_axil_rdata,
  output logic [1:0]          s_axil_rresp,
  output logic                s_axil_rvalid,
  input  logic                s_axil_rready,
  // ---------------- AXI4 master: DRAM ----------------
  output logic [AXI_IDW-1:0]  m_axi_awid,
  output logic [31:0]         m_axi_awaddr,
  output logic [7:0]          m_axi_awlen,
  output logic [2:0]          m_axi_awsize,
  output logic [1:0]          m_axi_awburst,
  output logic                m_axi_awlock,
  output logic [3:0]          m_axi_awcache,
  output logic [2:0]          m_axi_awprot,
  output logic                m_axi_awvalid,
  input  logic                m_axi_awready,
  output logic [AXI_DW-1:0]   m_axi_wdata,
  output logic [AXI_DW/8-1:0] m_axi_wstrb,
  output logic                m_axi_wlast,
  output logic                m_axi_wvalid,
  input  logic                m_axi_wready,
  input  logic [AXI_IDW-1:0]  m_axi_bid,
  input  logic [1:0]          m_axi_bresp,
  input  logic                m_axi_bvalid,
  output logic                m_axi_bready,
  output logic [AXI_IDW-1:0]  m_axi_arid,
  output logic [31:0]         m_axi_araddr,
  output logic [7:0]          m_axi_arlen,
  output logic [2:0]          m_axi_arsize,
  output logic [1:0]          m_axi_arburst,
  output logic                m_axi_arlock,
  output logic [3:0]          m_axi_arcache,
  output logic [2:0]          m_axi_arprot,
  output logic                m_axi_arvalid,
  input  logic                m_axi_arready,
  input  logic [AXI_IDW-1:0]  m_axi_rid,
  input  logic [AXI_DW-1:0]   m_axi_rdata,
  input  logic [1:0]          m_axi_rresp,
  input  logic                m_axi_rlast,
  input  logic                m_axi_rvalid,
  output logic                m_axi_rready,
  // ---------------- interrupt ----------------
  output logic                irq_done
);
  // =================================================================================
  // Reset: assert asynchronously, release synchronously; SOFT_RESET resets the GPU part
  // =================================================================================
  logic [1:0] rst_pipe;
  logic       rst_sync_n;      // board reset, synchronized to clk
  logic       soft_reset;      // pulse from CTRL.SOFT_RESET
  logic       gpu_rst_n;       // cores, dispatcher, arbiter, atomic unit

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) rst_pipe <= 2'b00;
    else        rst_pipe <= {rst_pipe[0], 1'b1};
  end
  assign rst_sync_n = rst_pipe[1];

  always_ff @(posedge clk) gpu_rst_n <= rst_sync_n && !soft_reset;

  // =================================================================================
  // Host interface and dispatcher
  // =================================================================================
  logic        start, disp_busy, disp_done, disp_error;
  err_t        disp_error_code;
  logic [31:0] kernel_pc, args_ptr, num_wg, launch_wgid;
  logic [6:0]  wg_size;
  logic        kernel_start;
  logic [NUM_CORES-1:0]      launch, core_idle, core_wg_done, core_error;
  logic [NUM_CORES-1:0][2:0] core_error_code;

  ember_host_if u_host (
    .clk, .rst_n (rst_sync_n),
    .s_axil_awaddr, .s_axil_awprot, .s_axil_awvalid, .s_axil_awready,
    .s_axil_wdata, .s_axil_wstrb, .s_axil_wvalid, .s_axil_wready,
    .s_axil_bresp, .s_axil_bvalid, .s_axil_bready,
    .s_axil_araddr, .s_axil_arprot, .s_axil_arvalid, .s_axil_arready,
    .s_axil_rdata, .s_axil_rresp, .s_axil_rvalid, .s_axil_rready,
    .start, .soft_reset, .kernel_pc, .args_ptr, .num_wg, .wg_size,
    .disp_done, .disp_error, .disp_error_code, .irq_done
  );

  ember_dispatcher #(.N(NUM_CORES)) u_disp (
    .clk, .rst_n (gpu_rst_n),
    .start, .num_wg,
    .busy (disp_busy), .done (disp_done), .error (disp_error), .error_code (disp_error_code),
    .kernel_start, .launch, .launch_wgid,
    .core_idle, .core_wg_done, .core_error, .core_error_code
  );

  // =================================================================================
  // Cores. Arbiter port 2c is core c's I-cache, port 2c+1 its D-cache.
  // =================================================================================
  localparam int NP = 2 * NUM_CORES;
  logic [NP-1:0]                 a_req_valid, a_req_ready, a_resp_valid;
  logic [NP-1:0][1:0]            a_req_cmd;
  logic [NP-1:0][31:0]           a_req_addr;
  logic [NP-1:0][LINE_BITS-1:0]  a_req_wdata;
  logic [NP-1:0][LINE_BYTES-1:0] a_req_wstrb;
  logic [LINE_BITS-1:0]          a_resp_rdata;

  for (genvar c = 0; c < NUM_CORES; c++) begin : g_core
    mem_cmd_t dcmd;
    err_t     ecode;

    ember_core #(.CORE_ID(c)) u_core (
      .clk, .rst_n (gpu_rst_n),
      .kernel_start, .launch (launch[c]), .launch_wgid, .kernel_pc, .args_ptr, .num_wg, .wg_size,
      .idle            (core_idle[c]),
      .wg_done         (core_wg_done[c]),
      .error           (core_error[c]),
      .error_code      (ecode),
      .imem_req_valid  (a_req_valid[2*c]),
      .imem_req_ready  (a_req_ready[2*c]),
      .imem_req_addr   (a_req_addr[2*c]),
      .imem_resp_valid (a_resp_valid[2*c]),
      .imem_resp_rdata (a_resp_rdata),
      .dmem_req_valid  (a_req_valid[2*c+1]),
      .dmem_req_ready  (a_req_ready[2*c+1]),
      .dmem_req_cmd    (dcmd),
      .dmem_req_addr   (a_req_addr[2*c+1]),
      .dmem_req_wdata  (a_req_wdata[2*c+1]),
      .dmem_req_wstrb  (a_req_wstrb[2*c+1]),
      .dmem_resp_valid (a_resp_valid[2*c+1]),
      .dmem_resp_rdata (a_resp_rdata)
    );

    assign core_error_code[c] = ecode;
    assign a_req_cmd[2*c]     = MEM_READ;     // the I-cache only reads
    assign a_req_wdata[2*c]   = '0;
    assign a_req_wstrb[2*c]   = '0;
    assign a_req_cmd[2*c+1]   = dcmd;
  end

  // =================================================================================
  // Memory path: arbiter -> atomic unit -> AXI4 master
  // =================================================================================
  logic                  m_req_valid, m_req_ready, m_resp_valid;
  mem_cmd_t              m_req_cmd;
  logic [31:0]           m_req_addr;
  logic [LINE_BITS-1:0]  m_req_wdata, m_resp_rdata;
  logic [LINE_BYTES-1:0] m_req_wstrb;
  logic                  d_req_valid, d_req_ready, d_resp_valid;
  mem_cmd_t              d_req_cmd;
  logic [31:0]           d_req_addr;
  logic [LINE_BITS-1:0]  d_req_wdata, d_resp_rdata;
  logic [LINE_BYTES-1:0] d_req_wstrb;

  ember_mem_arbiter #(.NUM_PORTS(NP)) u_arb (
    .clk, .rst_n (gpu_rst_n),
    .req_valid (a_req_valid), .req_ready (a_req_ready), .req_cmd (a_req_cmd),
    .req_addr (a_req_addr), .req_wdata (a_req_wdata), .req_wstrb (a_req_wstrb),
    .resp_valid (a_resp_valid), .resp_rdata (a_resp_rdata),
    .m_req_valid, .m_req_ready, .m_req_cmd, .m_req_addr, .m_req_wdata, .m_req_wstrb,
    .m_resp_valid, .m_resp_rdata
  );

  ember_atomic_unit u_atomic (
    .clk, .rst_n (gpu_rst_n),
    .up_req_valid (m_req_valid), .up_req_ready (m_req_ready), .up_req_cmd (m_req_cmd),
    .up_req_addr (m_req_addr), .up_req_wdata (m_req_wdata), .up_req_wstrb (m_req_wstrb),
    .up_resp_valid (m_resp_valid), .up_resp_rdata (m_resp_rdata),
    .dn_req_valid (d_req_valid), .dn_req_ready (d_req_ready), .dn_req_cmd (d_req_cmd),
    .dn_req_addr (d_req_addr), .dn_req_wdata (d_req_wdata), .dn_req_wstrb (d_req_wstrb),
    .dn_resp_valid (d_resp_valid), .dn_resp_rdata (d_resp_rdata)
  );

  // not reset by SOFT_RESET: an AXI burst that has started always finishes
  ember_mem_ctrl_wrapper #(.AXI_DW(AXI_DW), .AXI_IDW(AXI_IDW)) u_memctl (
    .clk, .rst_n (rst_sync_n),
    .req_valid (d_req_valid), .req_ready (d_req_ready), .req_cmd (d_req_cmd),
    .req_addr (d_req_addr), .req_wdata (d_req_wdata), .req_wstrb (d_req_wstrb),
    .resp_valid (d_resp_valid), .resp_rdata (d_resp_rdata),
    .m_axi_awid, .m_axi_awaddr, .m_axi_awlen, .m_axi_awsize, .m_axi_awburst, .m_axi_awlock,
    .m_axi_awcache, .m_axi_awprot, .m_axi_awvalid, .m_axi_awready,
    .m_axi_wdata, .m_axi_wstrb, .m_axi_wlast, .m_axi_wvalid, .m_axi_wready,
    .m_axi_bid, .m_axi_bresp, .m_axi_bvalid, .m_axi_bready,
    .m_axi_arid, .m_axi_araddr, .m_axi_arlen, .m_axi_arsize, .m_axi_arburst, .m_axi_arlock,
    .m_axi_arcache, .m_axi_arprot, .m_axi_arvalid, .m_axi_arready,
    .m_axi_rid, .m_axi_rdata, .m_axi_rresp, .m_axi_rlast, .m_axi_rvalid, .m_axi_rready
  );
endmodule
```

Three details of the wiring:

- **Port numbering.** Core *c*'s I-cache is arbiter port 2*c* and its D-cache port 2*c*+1. The I-cache port always sends `MEM_READ` with no write data, so those signals are tied off here rather than in the core.
- **Shared response bus.** All 8 ports receive the same `a_resp_rdata`; only the granted port sees `resp_valid`.
- **Generate loop.** The cores are created by a `for (genvar ...)` loop, so the number of cores is the package constant `NUM_CORES`.

### Parameterization

`NUM_CORES` in `ember_pkg` is the one knob that is meant to be turned. Changing it changes the number of core instances, the number of arbiter ports (2 × `NUM_CORES`), the width of the dispatcher's vectors, and the CONFIG register, so software discovers the new count without being recompiled. `NUM_CORES = 1` and `NUM_CORES = 2` are useful first steps on the FPGA, because they synthesize faster and leave more room.

What does not scale for free is the memory path. Every core shares one arbiter with one transaction in flight, so DRAM bandwidth per core falls as cores are added, and the arbiter's 512-bit request multiplexer grows with the port count, which eventually limits the clock frequency. A design with many more cores would use several memory channels, an L2 cache and a network-on-chip ([Chapter 21](21-chip-level-organization.md)).

`WARP_SIZE` and `NUM_WARPS` are also parameters, and most of the RTL is written in terms of them, but changing them changes the programming model (the meaning of `%lane` and `%tid`, the shared-memory bank count relative to the warp, the encoding of WG_SIZE), so v1 keeps them fixed at 8.

## 30.6 One launch, end to end

Let us follow `vadd` from Chapter 27 with *n* = 1000 elements and WG_SIZE = 64. The host needs ⌈1000 / 64⌉ = 16 workgroups; in the last one, threads with global index 1000 to 1023 find *i* ≥ *n* and skip the work through the kernel's bounds check.

```mermaid
sequenceDiagram
    participant H as Host runtime
    participant R as ember_host_if
    participant D as ember_dispatcher
    participant C as Cores 0-3
    participant M as Memory path and DRAM
    H->>M: write code, A, B and argument block (through the interconnect)
    H->>R: KERNEL_PC, ARGS_PTR, NUM_WG = 16, WG_SIZE = 64
    H->>R: CTRL = 1 (START)
    R->>R: checks pass, BUSY = 1, CYCLES = 0
    R->>D: start pulse
    D->>C: kernel_start (invalidate L1s, clear errors)
    D->>C: launch WG 0, 1, 2, 3 on cores 0, 1, 2, 3
    C->>M: instruction fetches, loads of A and B, stores of C
    C-->>D: core 2 reports wg_done
    D->>C: launch WG 4 on core 2
    Note over D,C: repeated until all 16 workgroups have finished
    D-->>R: done pulse, no error
    R->>R: BUSY = 0, DONE = 1, irq_done = 1
    H->>R: poll STATUS until DONE or ERROR
    H->>R: read CYCLES
    H->>M: read C
```

*Figure 30.4: A `vadd` launch. The host never talks to the cores; it writes DRAM and registers, and waits for DONE.*

Step by step, with the cycle-level detail from Chapters 28 to 30:

1. **Data in DRAM.** The host writes the 23 instruction words at 0x1000, the arrays A and B, and the argument block [A, B, C, n] at 0x800. These writes go through the AXI interconnect straight to the DDR3 controller; Ember is not involved.
2. **Registers.** Four AXI4-Lite writes set KERNEL_PC = 0x1000, ARGS_PTR = 0x800, NUM_WG = 16 and WG_SIZE = 64.
3. **START.** The write of 1 to CTRL is checked in the same cycle (`cfg_ok`). One cycle later `start` pulses, BUSY is 1 and CYCLES starts counting.
4. **Flush.** The dispatcher spends one cycle in FLUSH: every I-cache and D-cache drops all its lines. Whatever the host wrote to DRAM is now what the cores will see.
5. **Launch.** In the next four cycles, workgroups 0 to 3 go to cores 0 to 3. Each core starts 64 / 8 = 8 warps at 0x1000 with all lanes active.
6. **Execution.** Each warp fetches the kernel (the 23 instructions occupy two 64-byte lines, so each core's I-cache misses twice and then hits), reads its special registers, loads A[i] and B[i], adds, and stores C[i]. A warp's 8 consecutive words are half a line, so each load is one line request, and the neighboring warp may then hit on the same line. Each store is one write-through request per warp.
7. **Workgroup done.** When all 8 warps of a core have executed `EXIT` and its pipeline and caches are idle, the core pulses `wg_done`. The dispatcher counts it and gives the core the next workgroup.
8. **Grid done.** When the 16th workgroup finishes, the dispatcher pulses `done`. The host interface clears BUSY, sets DONE and raises `irq_done`. CYCLES stops.
9. **Results.** The host reads CYCLES and then C from DRAM. Because the L1 is write-through, every store already reached DRAM before its core reported done; no flush is needed.

The runtime of Chapter 31 performs steps 1 to 3 and 8 to 9 in its `launch` and `wait` functions.

## 30.7 On the Arty A7-100T

`ember_top` is not yet an FPGA design: it needs DRAM, a host, clocks and pins. Figure 30.5 shows the complete system on the Arty A7-100T board (Xilinx XC7A100T FPGA, 256 MiB of DDR3L on a 16-bit bus, a USB-UART bridge chip and a 100 MHz oscillator).

![Figure 30.5: The FPGA system around Ember](images/ch30-fpga-system.svg)

*Figure 30.5: The system on the board. A PC reaches the FPGA through the USB-UART chip and a UART-to-AXI bridge (or a soft CPU replaces the PC). One AXI interconnect connects two masters (the bridge and Ember's `m_axi_` port) to two slaves (Ember's registers and the DDR3 controller), and converts protocols and clock domains.*

### The building blocks

| Block | Source | Role |
|---|---|---|
| `ember_top` | this book | the GPU, added to the vendor's block design as an RTL module |
| DDR3 controller | vendor IP generator (on this FPGA family, the vendor's memory interface generator) | DDR3 PHY and controller with an AXI4 slave port; configured for the board's DDR3L part |
| UART-to-AXI bridge | Chapter 32, or a vendor debug bridge | turns the runtime's 'W'/'R' byte protocol (Chapter 31) into AXI4-Lite transactions |
| Soft CPU (alternative) | vendor or open-source | runs the host program on the FPGA instead of on a PC |
| AXI interconnect | vendor IP | address decoding, AXI4 ↔ AXI4-Lite conversion, clock-domain crossing to the DDR controller |
| Clocking wizard | vendor IP | makes the 100 MHz logic clock and the clocks the DDR IP needs from the board oscillator |

*Table 30.2: The FPGA system around Ember.*

The address map in Figure 30.5 (DRAM at 0x0000_0000, Ember's registers at 0x4000_0000) matches the defaults of Chapter 31's UART backend. Ember's own `m_axi_` port only needs to reach DRAM, and Ember's addresses are DRAM addresses: the GPU address 0x1000 is the first word of the kernel the host wrote at 0x0000_1000.

### Clocks and clock-domain crossing

The DDR3 controller IP runs its user interface on its own clock, set by the memory configuration (with a 4:1 ratio it is a quarter of the DRAM clock), and that clock is generally not Ember's 100 MHz. The crossing between the two is done by an AXI clock converter, either a separate IP or built into the interconnect. Such converters are built from asynchronous FIFOs with Gray-coded pointers, the textbook-safe way to cross clock domains. The rest of the system (bridge, interconnect slave side, Ember) runs on the 100 MHz clock.

The DDR IP also needs input clocks of its own (typically a system clock and a 200 MHz reference clock for the I/O delay calibration logic on this FPGA family). Take the values from the board vendor's reference design for the DDR3 part on the board rather than guessing them.

### Reset

Hold Ember in reset until the system is ready: drive `rst_n` low while the board reset button is pressed, while the clocking wizard is not yet locked, and until the DDR controller reports calibration complete. Because `ember_top` synchronizes `rst_n` internally, these conditions can simply be ANDed together.

### Timing constraints

Only the input clock needs to be declared by hand; the tools derive the clocks generated by the clocking wizard and the DDR IP automatically. Pin locations and I/O standards should be copied from the board vendor's master constraints file. A minimal constraints file looks like this (the port names are those of your top-level wrapper):

```tcl
# 100 MHz board oscillator: period 10 ns
create_clock -name clk_board -period 10.000 [get_ports clk_100mhz]

# The reset button is asynchronous and synchronized inside ember_top
set_false_path -from [get_ports reset_btn_n]

# Pin locations and I/O standards: copy from the board's master constraints file
```

The false path covers only the asynchronous button input; the path from the synchronizer's output to the rest of the design is an ordinary synchronous path and is timed. After implementation, the timing report must show no negative slack at 100 MHz. The likely critical paths are the ones named in Chapter 28 (the single-cycle `MAD`, the FMA alignment and normalization shifts) and the wide multiplexers of the LSU and the arbiter.

### Resource estimate

The following figures are rough estimates for `NUM_CORES = 4`, from the structure of the RTL; the real numbers come from synthesis in Chapter 32.

| Resource | XC7A100T | Ember (estimate) | Main users |
|---|---|---|---|
| Block RAM (36 Kbit) | 135 | 64, plus up to 64 more if the caches map to block RAM | register files 48, shared memory 16 |
| DSP slices | 240 | about 160 | integer `MUL`/`MAD` (3 per lane), FP significand multiply (2 per lane) |
| LUTs | 63,400 | likely 40,000 to 60,000 | FMA datapaths, ALUs, LSU and arbiter multiplexers, cache arrays |
| Flip-flops | 126,800 | likely 30,000 to 45,000 | operand and FPU pipeline registers, line buffers, scoreboards |

*Table 30.3: Rough resource estimates for Ember v1. The LUT figure is the most uncertain, and the DDR controller, interconnect and bridge need several thousand more.*

The LUT estimate is close to the device's capacity. The practical plan is to build `NUM_CORES = 1` first, read the utilization report, and scale up to 2 and then 4 cores while there is room.

### Bring-up checklist

When the bitstream is loaded, test the system from the outside in, so that each step relies only on what earlier steps proved:

1. The DDR controller reports calibration complete (route the signal to an LED).
2. Through the bridge, write and read back a few DRAM words. This tests the bridge, the interconnect and the DDR3 controller without Ember.
3. Read CONFIG at 0x4000_0020: it must return 0x01080804 (or the core count you built). Read STATUS: it must be 0.
4. Launch a kernel that is a single `EXIT` (0xFC000000) with NUM_WG = 1 and WG_SIZE = 8. STATUS must show DONE, and CYCLES a small number.
5. Launch with WG_SIZE = 12: STATUS must show ERROR and ERROR_CODE 4. Then write SOFT_RESET and check that STATUS is 0 again.
6. Run `vadd` with small *n* and compare C with the reference simulator of Chapter 31; then grow *n* and record CYCLES.
7. Run the random-program and kernel tests of Chapter 32 on the hardware.

A UART at 115,200 baud moves roughly 11 KB of payload per second at best (less with the bridge protocol's command bytes), so loading megabytes of input takes minutes. For larger experiments, generate the input on the FPGA (a soft CPU or a small kernel) or use a faster host link.

## 30.8 What Ember v1 leaves out

A working GPU in a few thousand lines of RTL is possible because v1 leaves out a lot. Each item below is a natural next project, and the chapters in parentheses explain how real GPUs do it.

- **Memory-level parallelism:** one transaction in flight, blocking caches, no L2 (Chapters [12](12-shared-memory-and-caches.md), [14](14-off-chip-memory.md)).
- **Byte and half-word accesses, more atomics** (compare-and-swap, exchange, min/max) ([Chapter 16](16-synchronization-and-consistency.md)).
- **Virtual memory:** Ember uses physical addresses and has no protection between kernels ([Chapter 15](15-virtual-memory.md)).
- **Several workgroups per core**, which would hide more latency when workgroups are small ([Chapter 6](06-latency-hiding-and-scheduling.md)).
- **Graphics:** no rasterizer, texture units or render output units (Chapters [17](17-graphics-pipeline.md) to [20](20-modern-graphics-features.md)).
- **Queues and command processing:** the host writes registers directly instead of submitting command buffers ([Chapter 22](22-host-interface-and-software-stack.md)).
- **Clock gating and power management** ([Chapter 24](24-power-clocks-thermals.md)), and **performance counters** beyond CYCLES ([Chapter 25](25-performance-analysis.md)).

## Key Takeaways

- The host interface is a register map with side effects; decisions such as "SOFT_RESET wins over START" and "DONE and ERROR are exclusive" must be written down so that the RTL and the reference simulator agree.
- The dispatcher is a three-state machine that launches one workgroup per idle core per cycle and counts finished workgroups; after an error it stops launching, drains, then reports.
- Resets are asserted asynchronously and released synchronously through a two-flop synchronizer; inside, every module uses a simple synchronous reset.
- A soft reset domain lets the host recover the GPU without resetting its own access path, and the AXI wrapper stays out of it so that no burst is cut in half.
- `ember_top` is mostly wiring, and `NUM_CORES` is the single knob that scales it; the shared memory path is what does not scale.
- On an FPGA the GPU needs a vendor DRAM controller, a host bridge, an interconnect with clock-domain crossing, a clock generator and constraints; bring-up proceeds from the outside in.

## Check Your Understanding

1. The host writes WG_SIZE = 40 and NUM_WG = 3, then START. What do STATUS and ERROR_CODE show? What if WG_SIZE = 72?

<details>
<summary>Answer</summary>

40 is a multiple of 8 between 8 and 64, so the launch is valid: STATUS shows BUSY, then DONE (assuming the kernel is correct), and ERROR_CODE is 0. With WG_SIZE = 72 the check fails: nothing is launched, STATUS shows ERROR = 1 (BUSY = 0, DONE = 0) and ERROR_CODE is 4.

</details>

2. Core 1 reports an illegal instruction while cores 0, 2 and 3 are still running their workgroups. What does the dispatcher do, and when does the host see ERROR?

<details>
<summary>Answer</summary>

It records the error and code, stops launching new workgroups, and waits until every core is idle, which happens when cores 0, 2 and 3 have finished their current workgroups. Then it pulses `done` with the error, and the host interface sets ERROR = 1 and ERROR_CODE = 2.

</details>

3. Why is reset released synchronously but asserted asynchronously? What could go wrong with a fully asynchronous release?

<details>
<summary>Answer</summary>

Asynchronous assertion puts the design into reset immediately, even without a running clock. Synchronous release makes every flip-flop leave reset on the same clock edge. With an asynchronous release close to a clock edge, some flip-flops would leave reset one cycle before others (or go metastable), so interacting state machines could start out of step and reach impossible states.

</details>

4. Why does SOFT_RESET not reset the host interface or the memory controller wrapper?

<details>
<summary>Answer</summary>

The host interface must keep working so that the host can write SOFT_RESET and read STATUS; resetting it would also drop an AXI4-Lite transaction in progress. The wrapper may be in the middle of an AXI burst; resetting it would leave the DDR controller waiting for beats that never come. It finishes the burst, and its stray response is ignored by the freshly reset atomic unit.

</details>

5. You build Ember with `NUM_CORES = 2`. What value does CONFIG return, and what in the RTL changes?

<details>
<summary>Answer</summary>

0x01080802. The generate loop creates two cores, the arbiter has 4 ports, the dispatcher's vectors are 2 bits wide, and the host interface reports 2 cores in CONFIG[7:0]. No other source change is needed.

</details>

6. On the Arty board, why is the AXI interconnect between Ember and the DDR3 controller more than a wire?

<details>
<summary>Answer</summary>

It decodes addresses (the host bridge reaches both the registers and DRAM, Ember reaches DRAM), arbitrates between two masters for the DDR controller, converts AXI4 to AXI4-Lite for the register port, and crosses from the 100 MHz clock domain to the DDR controller's user-interface clock.

</details>

## Further Reading

- Clifford E. Cummings and Don Mills, "Synchronous Resets? Asynchronous Resets? I am so confused! How will I ever know which to use?", SNUG San Jose 2002. The reset synchronizer and the trade-offs between reset styles.
- Clifford E. Cummings, "Clock Domain Crossing (CDC) Design & Verification Techniques Using SystemVerilog", SNUG Boston 2008. Synchronizers and asynchronous FIFOs.
- Arm, *AMBA AXI and ACE Protocol Specification* (document IHI 0022). AXI4 and AXI4-Lite channels and handshake rules.
- AMD/Xilinx, *7 Series FPGAs Memory Interface Solutions User Guide* (UG586). The DDR3 controller IP for this FPGA family, including its native and AXI4 interfaces.
- Digilent, *Arty A7 Reference Manual*. The board's DDR3L, clocking, USB-UART and pin assignments.

---

[← Previous: Building the Memory Subsystem in RTL](29-memory-subsystem-rtl.md) · [Index](README.md) · [Next: Software for Our GPU →](31-software-for-our-gpu.md)
