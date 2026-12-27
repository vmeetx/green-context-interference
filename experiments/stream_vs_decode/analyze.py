"""Prefill and the copy kernel next to the stream kernel and next to decode (Sections 4 and 6).

The slowdown comes from the GPU timer. The bandwidth is averaged over the whole run of the colocated kernel, because
launches cannot be counted for the stream kernel. Its share is therefore an upper bound.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import Table, bandwidth_share

table = Table("stream_vs_decode")
print("session  colocated  slowdown of prefill  share next to copy  proportional")
for session in table.sessions:
    for colocated in ("stream", "decode1"):
        share, proportional = bandwidth_share(table, session, colocated)
        print("%-7s  %-9s  %.3f                %.1f%%               %.1f%%"
              % (session, colocated, table.mean(session, "prefill_" + colocated, "slowdown_timer"), 100 * share, 100 * proportional))

print("\nnext to prefill, decode compared with the stream kernel")
for session in table.sessions:
    gbps = [table.mean(session, "prefill_" + k, "colocated_gbps") for k in ("decode1", "stream")]
    added = [table.mean(session, "prefill_" + k, "slowdown_timer") - 1 for k in ("decode1", "stream")]
    print("%-7s  %.1f times the bandwidth, %.0f times the added time" % (session, gbps[0] / gbps[1], added[0] / added[1]))
