"""Slowdown of two prefill kernels next to a bursty and a steady reader with the same average bandwidth (Section 6).

We interpolate between the two nearest paced speeds to get the slowdown that a steady reader would cause at the
bandwidth of the bursty reader, and compare the added times (slowdown minus one).
"""
import sys
from pathlib import Path
import math
from statistics import fmean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import Table

# 97.5% quantiles of the t distribution for 1 to 19 degrees of freedom
T_975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
         2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093]
PACED = ("paced7000", "paced9500", "paced12500")


def by_repetition(table, session, run):
    """repetition -> (bandwidth of the reader in GB/s, added time)"""
    return {r["repetition"]: (float(r["colocated_gbps"]), float(r["slowdown"]) - 1)
            for r in table.rows if r["session"] == session and r["run"] == run}


def interpolate(points, x):
    points = sorted(points)
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return None


def main():
    table, latency = Table("bursty_vs_paced"), Table("bursty_vs_paced_latency")
    print("session  kernel    reader   slowdown: bursty  steady   ratio of added times (95% interval)")
    for session in table.sessions:
        for kernel in ("prefill", "prefill2"):
            bursty = by_repetition(table, session, kernel + "_bursty")
            paced = [by_repetition(table, session, "%s_%s" % (kernel, p)) for p in PACED]
            logs, steady = [], []
            for repetition, (gbps, added) in bursty.items():
                same_speed = interpolate([p[repetition] for p in paced if repetition in p], gbps)
                if same_speed is None:
                    print("the paced speeds do not bracket the bursty reader in repetition", repetition)
                    continue
                steady.append(same_speed)
                logs.append(math.log(added / same_speed))
            if len(logs) < 2:
                print(session, kernel, "needs at least two repetitions")
                continue
            half = T_975[min(len(logs) - 1, len(T_975)) - 1] * stdev(logs) / math.sqrt(len(logs))
            print("%-7s  %-8s  %.2f TB/s        %.2f    %.2f    %.2f (%.2f to %.2f)"
                  % (session, kernel, fmean(b[0] for b in bursty.values()) / 1000, 1 + fmean(b[1] for b in bursty.values()), 1 + fmean(steady),
                     math.exp(fmean(logs)), math.exp(fmean(logs) - half), math.exp(fmean(logs) + half)))
    print("\nrange of the ratio if the bandwidth of the bursty reader were 5% lower or higher")
    for session in table.sessions:
        for kernel in ("prefill", "prefill2"):
            points = [(table.mean(session, "%s_%s" % (kernel, p), "colocated_gbps"), table.mean(session, "%s_%s" % (kernel, p)) - 1) for p in PACED]
            gbps, added = table.mean(session, kernel + "_bursty", "colocated_gbps"), table.mean(session, kernel + "_bursty") - 1
            steady = [interpolate(points, gbps * f) for f in (1.05, 0.95)]
            text = "%.1f to %.1f" % tuple(added / s for s in steady) if all(steady) else "outside the paced speeds"
            print("%-7s  %-8s  %s   (paced speeds: %s TB/s)" % (session, kernel, text, ", ".join("%.2f" % (g / 1000) for g, _ in points)))
    print("\nshare of the time of a latency probe that goes to reads of 1,300 cycles or more")
    for session in latency.sessions:
        print("%-7s " % session, "  ".join("%s %.1f%%" % (r, 100 * latency.mean(session, "latency_" + r, "long_read_share")) for r in ("full", "bursty") + PACED))


if __name__ == "__main__":
    main()
