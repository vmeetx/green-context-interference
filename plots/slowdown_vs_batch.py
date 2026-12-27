"""Figure 2: slowdown of prefill next to decode at five batch sizes."""
from style import COLOR, plt, save
from common import Table, bootstrap
from statistics import fmean

BATCHES = [1, 8, 16, 64, 256]
table = Table("batch_size")
fig, ax = plt.subplots(figsize=(3.3, 2.1))
for session, (color, marker) in zip(table.sessions, COLOR):
    samples = [table.values(session, "prefill_decode%d" % b, "slowdown") for b in BATCHES]
    means = [fmean(s) for s in samples]
    intervals = [bootstrap(fmean, s) for s in samples]
    ax.errorbar(range(5), means, yerr=[[m - low for m, (low, _) in zip(means, intervals)], [high - m for m, (_, high) in zip(means, intervals)]],
                color=color, marker=marker, elinewidth=0.6, label=session)
ax.set_xticks(range(5), [str(b) for b in BATCHES])
ax.set_xlabel("decode batch size")
ax.set_ylabel("slowdown of prefill")
ax.set_ylim(1, 2.15)
ax.legend(loc="lower left")
save(fig, "slowdown_vs_batch")
