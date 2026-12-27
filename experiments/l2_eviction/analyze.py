"""Does it help prefill to keep its activations in L2, or to evict the weights of decode first? (Section 8)

Prints the change of the added time, without the part that comes from a lower SM clock.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import Table, bootstrap, without_clock
from statistics import fmean

table = Table("l2_eviction")


def added_times(session, run):
    return [without_clock(s, c) for s, c in table.pairs(session, run, "slowdown_median", "clock_ratio_during")]


def change(without, with_it):
    return 100 * (fmean(with_it) / fmean(without) - 1)


for session in table.sessions:
    for name, without, with_it in (("activations kept in L2", "prefill_decode1_keep_unrelated", "prefill_decode1_keep_activations"),
                                   ("weights of decode evicted first", "prefill_decode1", "prefill_decode1_evict_weights")):
        samples = added_times(session, without), added_times(session, with_it)
        print("%s  %-32s added time %+.2f%% (%.1f to %.1f)" % ((session, name, change(*samples)) + bootstrap(change, *samples)))
