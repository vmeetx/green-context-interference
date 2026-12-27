"""The GEMM kernels that cuBLASLt proposes, and what choosing by isolated run time costs (Section 7)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import Table

table = Table("gemm_selection_candidates")
print("predicted waves of the candidates, in the order of the cuBLASLt heuristic")
for sms in (132, 92, 44, 36):
    rows = [r for r in table.rows if int(r["sms"]) == sms]
    rows = [r for r in rows if all(r[c] == rows[0][c] for c in ("session", "run", "repetition"))]   # every query gives the same list
    print("  %3d SMs: %s" % (sms, "  ".join("%.1f" % float(r["waves"]) for r in rows)))

table = Table("gemm_selection")
print("\nthroughput of the colocated down projection, compared with the best of the eight candidates")
for session in table.sessions:
    for measured in ("decode", "prefill"):
        runs = ["%s_candidate%d" % (measured, i) for i in range(8)]
        alone = [table.mean(session, r, "colocated_alone_launches_per_s") for r in runs]
        beside = [table.mean(session, r, "colocated_launches_per_s") for r in runs]
        fastest_alone = alone.index(max(alone))
        loss = [100 * (1 - b / max(beside)) for b in beside]
        print("  %s, next to %-7s  fastest alone (candidate %d): -%.1f%%   first choice of the heuristic: -%.1f%%"
              % (session, measured + ":", fastest_alone, loss[fastest_alone], loss[0]))
