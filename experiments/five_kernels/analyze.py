"""Slowdown of five kernels next to decode at batch sizes 1 and 8 (Section 5)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import Table

table = Table("five_kernels")
print("session  kernel    batch 1  batch 8")
for session in table.sessions:
    for kernel in ("prefill", "prefill2", "decode", "decode2", "copy"):
        print("%-7s  %-8s  %.2f     %.2f" % (session, kernel, table.mean(session, kernel + "_decode1"), table.mean(session, kernel + "_decode8")))
