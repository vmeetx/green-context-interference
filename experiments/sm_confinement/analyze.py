"""Run time with the SMs of the other partition idle, divided by the run time with them occupied (Section 8)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import Table, bootstrap
from statistics import fmean

table = Table("sm_confinement")
for session in table.sessions:
    for run in ("confined_prefill2", "unconfined_prefill2"):
        ratios = table.values(session, run, "idle_over_held")
        print("%s  %-20s %.3f (%.3f to %.3f)" % ((session, run, fmean(ratios)) + bootstrap(fmean, ratios)))
