"""Slowdown next to a kernel that does not use memory (Section 8).

The typical launch (median) is not slowed. The mean of prefill is much higher, because about one launch per block
stalls for roughly 0.65 ms. We do not know the cause of this stall.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import Table

table = Table("compute_only")
print("session  kernel   median launch  mean launch")
for session in table.sessions:
    for kernel in ("prefill", "copy8", "copy12", "copy16"):
        run = kernel + "_spin"
        print("%-7s  %-7s  %+.2f%%         %+.2f%%"
              % (session, kernel, 100 * (table.mean(session, run, "slowdown_median") - 1), 100 * (table.mean(session, run, "slowdown") - 1)))
