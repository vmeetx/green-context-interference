"""Helpers for the analysis scripts and the plots."""
import csv
import random
import sys
from pathlib import Path
from statistics import fmean, median

ROOT = Path(__file__).resolve().parent.parent


class Table:
    """The rows of data/<name>.csv. Each row is one run of the program."""

    def __init__(self, name):
        # A directory given on the command line replaces data/, for tables made from your own runs.
        folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"
        with open(folder / (name + ".csv"), newline="") as f:
            self.rows = list(csv.DictReader(f))
        self.sessions = sorted({r["session"] for r in self.rows})

    def values(self, session, run, column):
        """One number per repetition."""
        out = [float(r[column]) for r in self.rows if r["session"] == session and r["run"] == run and r[column]]
        if not out:
            raise KeyError("no %s for run %s in session %s" % (column, run, session))
        return out

    def pairs(self, session, run, first, second):
        """Two columns of the same rows. Leaves out rows in which one of them is missing."""
        return [(float(r[first]), float(r[second])) for r in self.rows
                if r["session"] == session and r["run"] == run and r[first] and r[second]]

    def mean(self, session, run, column="slowdown"):
        return fmean(self.values(session, run, column))


def bootstrap(statistic, *samples, rounds=10000):
    """95% confidence interval of statistic(*samples), resampling the repetitions of each sample."""
    rng = random.Random(1)
    draws = sorted(statistic(*[rng.choices(s, k=len(s)) for s in samples]) for _ in range(rounds))
    return draws[int(0.025 * rounds)], draws[int(0.975 * rounds)]


def without_clock(slowdown, clock_ratio):
    """The added time that is left after subtracting what the lower SM clock adds."""
    return slowdown - 1 / clock_ratio


def bandwidth_share(table, session, colocated):
    """Share of the bandwidth that the colocated kernel gets next to the copy kernel: (measured, demand-proportional).

    Measured counts only the launches of the colocated kernel inside the block of copies. Demand-proportional
    divides the bandwidth in proportion to what each of the two kernels reaches alone.
    """
    run = "copy_" + colocated
    copy_alone = table.mean(session, "copy_alone", "measured_alone_gbps")
    copy_next_to_it = copy_alone / table.mean(session, run, "slowdown_timer")
    try:
        beside = table.mean(session, run, "colocated_gbps_in_block")
    except KeyError:   # stream and reader are a single launch, so only their average over the whole launch is known
        beside = table.mean(session, run, "colocated_gbps")
    alone = table.mean(session, run, "colocated_alone_gbps")
    return beside / (beside + copy_next_to_it), alone / (alone + copy_alone)
