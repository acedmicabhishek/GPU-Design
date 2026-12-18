# cocotb tests of Chapter 32. NOT RUN FOR THE BOOK (no simulator was available).
# Written for cocotb 1.9 (cocotb 2.0 renames TOPLEVEL to COCOTB_TOPLEVEL and
# MODULE to COCOTB_TEST_MODULES).
#
#   make TEST=alu                         ember_alu against ember_sim.alu
#   make TEST=top                         ember_top system tests (needs cocotbext-axi)
#   make TEST=top WAVES=1                 the same, with an FST waveform
#
# RTL_DIR must point at the SystemVerilog sources of Chapters 28-30. Use
# Verilator: Chapter 28's RTL uses packed arrays of structs and enum-typed ports,
# which Icarus Verilog does not fully support.

SIM           ?= verilator
TOPLEVEL_LANG ?= verilog
RTL_DIR       ?= ../../ember-rtl
TEST          ?= alu

ifeq ($(TEST),alu)
    TOPLEVEL        = ember_alu
    MODULE          = test_ember_alu
    VERILOG_SOURCES = $(RTL_DIR)/ember_pkg.sv $(RTL_DIR)/ember_alu.sv
else
    TOPLEVEL        = ember_top
    MODULE          = test_ember_top
    # the package first, then the other modules, then the tracer
    VERILOG_SOURCES = $(RTL_DIR)/ember_pkg.sv \
                      $(filter-out $(RTL_DIR)/ember_pkg.sv,$(wildcard $(RTL_DIR)/*.sv)) \
                      $(CURDIR)/ember_commit_tracer.sv
    COMPILE_ARGS   += -DEMBER_TRACE   # ember_commit_tracer.sv adds its bind statement
endif

ifeq ($(SIM),icarus)
    COMPILE_ARGS += -g2012
endif
ifeq ($(SIM),verilator)
    EXTRA_ARGS += --assert
    ifeq ($(WAVES),1)
        EXTRA_ARGS += --trace-fst --trace-structs
    endif
endif

include $(shell cocotb-config --makefiles)/Makefile.sim
