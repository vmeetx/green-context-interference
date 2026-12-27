"""Slowdown of five kernels next to decode for four SM allocations (Section 5)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import Table

table = Table("sm_split")
print("session  kernel    24 SMs  40 SMs  64 SMs  88 SMs")
for session in table.sessions:
    for kernel in ("prefill", "prefill2", "decode", "decode2", "copy"):
        slowdowns = [table.mean(session, "%s_%dsms_decode1" % (kernel, sms)) for sms in (24, 40, 64, 88)]
        print("%-7s  %-8s  %s" % (session, kernel, "   ".join("%.3f" % s for s in slowdowns)))
