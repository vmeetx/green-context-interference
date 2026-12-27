#!/usr/bin/env python3
"""Turn the output folders of one experiment into small tables, one row per run.

usage: collect.py RUNS_DIR OUT_DIR

RUNS_DIR is runs/<experiment> as written by scripts/run.sh: <session>/<repetition>_<run name>/.
Writes OUT_DIR/<experiment>.csv. If the experiment also has latency runs or candidate lists, these go to
<experiment>_latency.csv or <experiment>_candidates.csv. The columns are explained in the README.
"""
import csv
import json
import math
import statistics
import sys
from pathlib import Path

LONG_READ_CYCLES = 1300


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def clock_ratio(blocks, column):
    """SM clock next to the colocated kernel divided by the clock alone."""
    clock = {phase: [float(b[column]) for b in blocks if b["phase"] == phase] for phase in ("alone", "colocated")}
    values = clock["alone"] + clock["colocated"]
    if not values or any(math.isnan(v) for v in values):
        return None
    return statistics.fmean(clock["colocated"]) / statistics.fmean(clock["alone"])


def share_lower_bound(info, blocks):
    """Smallest share of the bandwidth that the colocated kernel can have had next to the copy kernel.

    The colocated kernel runs longer than the block of measured launches. We assume that it ran at its
    isolated speed for all of the time outside the block, and count only what is left.
    """
    shares = []
    for b in blocks:
        block_ns = int(b["stop_ns"]) - int(b["start_ns"])
        total_ns = int(b["colocated_stop_ns"]) - int(b["colocated_start_ns"])
        inside = float(b["colocated_bytes"]) - info["colocated_alone_gbps"] * (total_ns - block_ns)
        copied = int(b["launches"]) * info["measured_bytes_per_launch"]
        shares.append(inside / (inside + copied))
    return statistics.median(shares)


def covered(block):
    """Share of the block of measured launches during which the colocated kernel was running."""
    start, stop = int(block["start_ns"]), int(block["stop_ns"])
    return (min(stop, int(block["colocated_stop_ns"])) - max(start, int(block["colocated_start_ns"]))) / (stop - start)


def pair(folder, info):
    blocks = rows(folder / "blocks.csv")
    if any(b["colocated_bytes"] and covered(b) < 0.9 for b in blocks):
        return None
    ms = {"alone": {}, "colocated": {}}
    for r in rows(folder / "launches.csv"):
        ms[r["phase"]].setdefault(r["block"], []).append(float(r["ms"]))
    mean_ms = {p: statistics.fmean(t for block in ms[p].values() for t in block) for p in ms}
    median_ms = {p: statistics.median(statistics.median(block) for block in ms[p].values()) for p in ms}

    def ns_per_launch(phase):
        chosen = [b for b in blocks if b["phase"] == phase]
        return sum(int(b["stop_ns"]) - int(b["start_ns"]) for b in chosen) / sum(int(b["launches"]) for b in chosen)

    out = {
        "ms_alone": mean_ms["alone"],
        "ms_colocated": mean_ms["colocated"],
        "slowdown": mean_ms["colocated"] / mean_ms["alone"],
        "slowdown_timer": ns_per_launch("colocated") / ns_per_launch("alone"),
        "slowdown_median": median_ms["colocated"] / median_ms["alone"],
        "clock_ratio_during": clock_ratio(blocks, "clock_during_ghz"),
        "clock_ratio_after": clock_ratio(blocks, "clock_after_ghz"),
    }
    if "measured_bytes_per_launch" in info:
        out["measured_alone_gbps"] = info["measured_bytes_per_launch"] / (mean_ms["alone"] * 1e6)

    together = [b for b in blocks if b["colocated_bytes"]]
    if not together:
        return out
    colocated_ns = [int(b["colocated_stop_ns"]) - int(b["colocated_start_ns"]) for b in together]
    out["colocated_alone_gbps"] = info.get("colocated_alone_gbps")
    out["colocated_gbps"] = sum(float(b["colocated_bytes"]) for b in together) / sum(colocated_ns)
    if "colocated_bytes_per_launch" in info:
        per_s = [float(b["colocated_launches_in_block"]) / (int(b["stop_ns"]) - int(b["start_ns"])) * 1e9 for b in together]
        out["colocated_gbps_in_block"] = statistics.fmean(per_s) * info["colocated_bytes_per_launch"] / 1e9
        out["colocated_alone_launches_per_s"] = info["colocated_alone_launches_per_s"]
        out["colocated_launches_per_s"] = statistics.fmean(per_s)
        out["colocated_busy"] = statistics.fmean(float(b["colocated_busy"]) for b in together)
        if "measured_bytes_per_launch" in info:
            out["share_lower_bound"] = share_lower_bound(info, together)
    return out


def phases_us(cycles, duration_ns):
    """Lengths of the busy and silent phases of the bursty reader, in microseconds, from the reads of one walk.

    The log of the read latency is averaged over 10 us and cut halfway between its low and its high level.
    """
    scale = duration_ns / 1000 / sum(cycles)
    ends, elapsed = [], 0
    for c in cycles:
        elapsed += c
        ends.append(elapsed * scale)
    total, i = [0.0], 0
    for us in range(int(ends[-1])):
        while ends[i] <= us:
            i += 1
        total.append(total[-1] + math.log(max(cycles[i], 1)))
    level = [total[t + 5] - total[t - 5] for t in range(5, len(total) - 6)]
    ordered = sorted(level)
    cut = (ordered[len(level) // 20] + ordered[-len(level) // 20]) / 2
    busy = [v >= cut for v in level]
    changes = [t for t in range(1, len(busy)) if busy[t] != busy[t - 1]]
    lengths = {True: [], False: []}
    for a, b in zip(changes, changes[1:]):
        if b - a >= 5:   # shorter ones are noise at the edges
            lengths[busy[a]].append(b - a)
    return lengths[True], lengths[False]


def latency(folder, info):
    walks = {}
    for r in rows(folder / "reads.csv"):
        if r["phase"] == "colocated":
            walks.setdefault(r["walk"], []).append(int(r["cycles"]))
    everything = [c for w in walks.values() for c in w]
    out = {"long_read_share": sum(c for c in everything if c >= LONG_READ_CYCLES) / sum(everything)}
    if int(info.get("active", 100)) < 100:
        busy, silent = [], []
        for r in rows(folder / "walks.csv"):
            if r["phase"] == "colocated":
                b, s = phases_us(walks[r["walk"]], float(r["duration_ns"]))
                busy += b
                silent += s
        out["busy_us"], out["silent_us"] = statistics.median(busy), statistics.median(silent)
        out["busy_share"] = out["busy_us"] / (out["busy_us"] + out["silent_us"])
    return out


def confinement(folder, info):
    ms = {"idle": [], "held": []}
    for r in rows(folder / "blocks.csv"):
        ms[r["other_sms"]].append(float(r["ms"]))
    idle, held = statistics.median(ms["idle"]), statistics.median(ms["held"])
    return {"ms_other_sms_idle": idle, "ms_other_sms_held": held, "idle_over_held": idle / held}


COLUMNS = {
    "pair": ["ms_alone", "ms_colocated", "slowdown", "slowdown_timer", "slowdown_median", "clock_ratio_during", "clock_ratio_after",
             "measured_alone_gbps", "colocated_alone_gbps", "colocated_gbps", "colocated_gbps_in_block", "share_lower_bound",
             "colocated_alone_launches_per_s", "colocated_launches_per_s", "colocated_busy"],
    "latency": ["long_read_share", "busy_us", "silent_us", "busy_share"],
    "confinement": ["ms_other_sms_idle", "ms_other_sms_held", "idle_over_held"],
    "candidates": ["sms", "rank", "algorithm", "tile", "split_k", "waves"],
}


def text(value):
    return "" if value is None else "%.6g" % value if isinstance(value, float) else str(value)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    tables = {}
    for folder in sorted(p for p in source.glob("*/*_*") if p.is_dir()):
        if not (folder / "run.json").is_file():
            print("left out, did not finish:", folder)
            continue
        if (folder / "other_processes.txt").is_file():
            print("left out, another program used the GPU:", folder)
            continue
        repetition, name = folder.name.split("_", 1)
        info = json.loads((folder / "run.json").read_text())
        command = info["command"]
        key = {"session": folder.parent.name, "run": name, "repetition": int(repetition)}
        if command == "candidates":
            found = rows(folder / "candidates.csv")
        else:
            row = {"pair": pair, "latency": latency, "confinement": confinement}[command](folder, info)
            if row is None:
                print("left out, the colocated kernel did not run during the whole block:", folder)
                continue
            found = [row]
        tables.setdefault(command, []).extend({**key, **f} for f in found)
    if not tables:
        sys.exit("no finished runs in %s" % source)
    target.mkdir(parents=True, exist_ok=True)
    for command, table in tables.items():
        path = target / (source.name + ("" if command == "pair" or len(tables) == 1 else "_" + command) + ".csv")
        table.sort(key=lambda r: (r["session"], r["run"], r["repetition"]))
        with open(path, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            columns = ["session", "run", "repetition"] + COLUMNS[command]
            w.writerow(columns)
            w.writerows([text(r.get(c)) for c in columns] for r in table)
        print("wrote %s (%d rows)" % (path, len(table)))


if __name__ == "__main__":
    main()
