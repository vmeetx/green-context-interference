"""Slowdown of prefill, and decode's share of the bandwidth, for five decode batch sizes (Sections 4 and 5)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import Table, bandwidth_share, bootstrap, without_clock
from statistics import fmean, median

table = Table("batch_size")
print("session  batch  slowdown (95% interval)   share  proportional  lower bound")
for session in table.sessions:
    for batch in (1, 8, 16, 64, 256):
        slowdowns = table.values(session, "prefill_decode%d" % batch, "slowdown")
        low, high = bootstrap(fmean, slowdowns)
        share, proportional = bandwidth_share(table, session, "decode%d" % batch)
        bound = median(table.values(session, "copy_decode%d" % batch, "share_lower_bound"))
        print("%-7s  %5d  %.3f (%.3f to %.3f)    %.1f%%         %.1f%%        %.1f%%"
              % (session, batch, fmean(slowdowns), low, high, 100 * share, 100 * proportional, 100 * bound))

print("\nSM clock next to decode at batch size 8")
for session in table.sessions:
    run = "prefill_decode8"
    rest = fmean(without_clock(s, c) for s, c in table.pairs(session, run, "slowdown", "clock_ratio_during"))
    print("%-7s  %.1f%% lower during the block, %.1f%% lower right after it; slowdown without this effect %.2f"
          % (session, 100 * (1 - table.mean(session, run, "clock_ratio_during")), 100 * (1 - table.mean(session, run, "clock_ratio_after")), 1 + rest))
