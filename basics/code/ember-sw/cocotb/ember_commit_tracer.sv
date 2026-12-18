// ember_commit_tracer.sv - simulation-only commit tracer (Chapter 32).
// NOT RUN FOR THE BOOK: no simulator was available. Connected to the signal
// names of Chapter 28's ember_core; adjust the bind statement if yours differ.
//
// One instance per core writes commit_core<CORE_ID>.trace, which
// ember_sim.read_rtl_trace() turns back into a program-order commit trace:
//   I cycle wg warp pc mask we rd          a warp-instruction left the issue stage
//   W cycle wg warp rd mask v0 v1 ... v7   a register-file write (v0 = lane 0)
// pc, mask and the lane values are hex; everything else is decimal.
//
// Never synthesize this file. The Makefile defines EMBER_TRACE, which enables
// the bind statement at the end.

module ember_commit_tracer #(
    parameter int CORE_ID = 0
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic [31:0]  wgid,          // workgroup this core is running
    // issue stage: one warp-instruction issued this cycle
    input  logic         issue_valid,
    input  logic [2:0]   issue_warp,    // warp slot = warp number within the workgroup
    input  logic [31:0]  issue_pc,
    input  logic [7:0]   issue_mask,    // active mask it executes with
    input  logic         issue_we,      // it writes a register (never r0)
    input  logic [4:0]   issue_rd,
    // register-file write port
    input  logic         wb_valid,
    input  logic [2:0]   wb_warp,
    input  logic [4:0]   wb_rd,
    input  logic [7:0]   wb_mask,       // lanes actually written
    input  logic [255:0] wb_data        // lane l in bits [32*l +: 32]
);
    int fd;
    longint unsigned cycle;

    initial begin
        fd = $fopen($sformatf("commit_core%0d.trace", CORE_ID), "w");
        if (fd == 0) $fatal(1, "ember_commit_tracer: cannot open the trace file");
    end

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

    final $fclose(fd);
endmodule

`ifdef EMBER_TRACE
// Attach one tracer to every ember_core without editing the design files.
bind ember_core ember_commit_tracer #(.CORE_ID(CORE_ID)) u_commit_tracer (
    .clk         (clk),
    .rst_n       (rst_n),
    .wgid        (wgid_q),
    .issue_valid (issue_valid),
    .issue_warp  (issue_wid),
    .issue_pc    (ib_pc[issue_wid]),
    .issue_mask  (warp_mask[issue_wid]),
    .issue_we    (iss.we),
    .issue_rd    (iss.rd),
    .wb_valid    (rf_we),
    .wb_warp     (rf_wwid),
    .wb_rd       (rf_wreg),
    .wb_mask     (rf_wmask),
    .wb_data     (rf_wdata)
);
`endif
