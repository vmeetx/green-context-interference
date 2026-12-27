"""Figure 4: slowdown of two prefill kernels next to a bursty and a paced reader."""
from style import COLOR, plt, save
from common import Table
from matplotlib.lines import Line2D

table = Table("bursty_vs_paced")
fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.95), sharey=True)
for ax, (kernel, title) in zip(axes, (("prefill", "prefill"), ("prefill2", "prefill 2"))):
    for session, (color, marker) in zip(table.sessions, COLOR):
        def point(reader):
            run = "%s_%s" % (kernel, reader)
            return table.mean(session, run, "colocated_gbps") / 1000, table.mean(session, run)
        ax.plot(*zip(*[point("paced%d" % p) for p in (12500, 9500, 7000)]), color=color, marker=marker)
        ax.plot(*point("bursty"), color=color, marker=marker, mfc="white", ms=5, ls="none")
    ax.set_title(title, fontsize=8.5, pad=3)
    ax.set_xlim(0.8, 1.7)
    ax.set_xticks([0.9, 1.2, 1.5])
    ax.set_ylim(0.98, 1.62)
    ax.set_xlabel("reader rate (TB/s)")
axes[0].set_ylabel("slowdown")
axes[0].legend(handles=[Line2D([], [], color="k", marker="o", mfc="white", ms=5, ls="none", label="bursts"),
                        Line2D([], [], color="k", marker="o", label="paced")], loc="upper left", fontsize=7.5)
axes[1].legend(handles=[Line2D([], [], color=c, marker=m, ls="none", label=s) for s, (c, m) in zip(table.sessions, COLOR)], loc="center left", fontsize=7.5)
fig.tight_layout(pad=0.3, w_pad=0.8)
save(fig, "slowdown_bursts")
