"""Slowdown of two prefill kernels when the reader is busy for a quarter instead of half of the time (Section 5).

The prediction assumes that, while the reader is busy, prefill is stopped for the same fraction of the time in both
cases. How long the reader is really busy comes from the latency of single reads.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import Table

table, latency = Table("shorter_bursts"), Table("shorter_bursts_latency")
for session in table.sessions:
    busy = {n: latency.mean(session, "latency_reader%dpct" % n, "busy_share") for n in (25, 50)}
    print("%s: the reader is busy for %.0f%% and %.0f%% of the time" % (session, 100 * busy[25], 100 * busy[50]))
    for kernel in ("prefill", "prefill2"):
        added = {n: table.mean(session, "%s_reader%dpct" % (kernel, n)) - 1 for n in (25, 50)}
        stopped = added[50] / (1 + added[50]) * busy[25] / busy[50]   # share of the run time of prefill
        predicted = stopped / (1 - stopped)
        print("  %-8s  slowdown at 50%%: %.2f   at 25%%: %.2f, predicted %.2f (added time %+.1f%% from the prediction)"
              % (kernel, 1 + added[50], 1 + added[25], 1 + predicted, 100 * (added[25] / predicted - 1)))
