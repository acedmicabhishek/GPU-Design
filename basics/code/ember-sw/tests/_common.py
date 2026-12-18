"""Shared helpers for the ember-sw tests. Run from basics/code/ember-sw:
    python3 -m unittest discover -s tests -v
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
KERNELS = os.path.join(ROOT, 'kernels')
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ember_as import assemble          # noqa: E402
from ember_sim import EmberSim         # noqa: E402

OUT = 0x20000                          # where test programs write results


def run_asm(src, num_wg=1, wg_size=8, args=(OUT,), trace=False, schedule='rr', init=None):
    """Assemble `src`, run it on a fresh simulator, return the simulator."""
    sim = EmberSim(trace=trace, schedule=schedule)
    for addr, words in (init or {}).items():
        for i, w in enumerate(words):
            sim.write_word(addr + 4 * i, w)
    sim.run_kernel(assemble(src).words, list(args), num_wg, wg_size)
    return sim


def read_words(sim, addr, n):
    return [sim.read_word(addr + 4 * i) for i in range(n)]


def kernel_path(name):
    return os.path.join(KERNELS, name)


def read_text(name):
    with open(kernel_path(name)) as fh:
        return fh.read()
