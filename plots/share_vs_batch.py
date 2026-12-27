"""Figure 1: share of the memory bandwidth that decode gets next to the copy kernel."""
from style import COLOR, plt, save
from common import Table, bandwidth_share
from matplotlib.lines import Line2D
from statistics import median

BATCHES = [1, 8, 16, 64, 256]
table = Table("batch_size")
fig, ax = plt.subplots(figsize=(3.3, 2.15))
for session, (color, marker) in zip(table.sessions, COLOR):
    shares = [bandwidth_share(table, session, "decode%d" % b) for b in BATCHES]
    ax.plot(range(5), [100 * s for s, _ in shares], color=color, marker=marker)
    ax.plot(range(5), [100 * p for _, p in shares], color=color, marker=marker, mfc="white", ls=":")
    bound = [median(table.values(session, "copy_decode%d" % b, "share_lower_bound")) for b in (1, 8)]
    ax.plot([0, 1], [100 * b for b in bound], color=color, marker="v", ls="none", ms=4.5)
ax.set_xticks(range(5), [str(b) for b in BATCHES])
ax.set_xlabel("decode batch size")
ax.set_ylabel("decode share of bandwidth (%)")
ax.set_ylim(34, 68)
ax.legend(handles=[Line2D([], [], color="k", label="measured"),
                   Line2D([], [], color="k", marker="v", ls="none", label="lower bound"),
                   Line2D([], [], color="k", ls=":", label="demand-proportional")]
          + [Line2D([], [], color=c, marker=m, ls="none", label=s) for s, (c, m) in zip(table.sessions, COLOR)],
          loc="lower left", fontsize=7.5)
save(fig, "share_vs_batch")
