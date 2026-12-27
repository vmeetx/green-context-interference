"""Slowdown of two prefill kernels next to decode that runs only part of the time (Section 5)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import Table

table = Table("duty_cycle")
print("session  kernel    batch  quarter  half   always")
for session in table.sessions:
    for kernel in ("prefill", "prefill2"):
        for batch in (1, 64):
            slowdowns = [table.mean(session, "%s_decode%d_%dpct" % (kernel, batch, active)) for active in (25, 50, 100)]
            print("%-7s  %-8s  %5d  %s" % (session, kernel, batch, "    ".join("%.2f" % s for s in slowdowns)))
