"""Slowdown of prefill next to a synthetic GEMV with 3 or 9 MB of loads in flight (Section 6).

Part of the slowdown comes from a lower SM clock. "Without clock" subtracts the time that the lower clock adds.
"""
import sys
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import Table, without_clock

table = Table("bytes_in_flight")
print("session  GEMV alone: 3 MB, 9 MB       slowdown: 3 MB  9 MB   ratio of added times  without clock")
for session in table.sessions:
    slowdown, rest, gbps = {}, {}, {}
    for size in ("3mb", "9mb"):
        run = "prefill_gemv" + size
        slowdown[size] = table.mean(session, run)
        rest[size] = fmean(without_clock(s, c) for s, c in table.pairs(session, run, "slowdown", "clock_ratio_during"))
        gbps[size] = table.mean(session, run, "colocated_alone_gbps") / 1000
    print("%-7s  %.2f, %.2f TB/s              %.2f            %.2f   %.2f                  %.2f"
          % (session, gbps["3mb"], gbps["9mb"], slowdown["3mb"], slowdown["9mb"],
             (slowdown["9mb"] - 1) / (slowdown["3mb"] - 1), rest["9mb"] / rest["3mb"]))
