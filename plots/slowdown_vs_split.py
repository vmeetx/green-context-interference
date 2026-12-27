"""Figure 3: slowdown of five kernels next to decode for four SM allocations. Error bars show the two nodes."""
from style import COLOR, plt, save
from common import Table

KERNELS = {"prefill": "prefill", "prefill2": "prefill 2", "decode": "decode", "decode2": "decode 2", "copy": "copy"}
SHADES = {24: "#08306b", 40: "#2f79b5", 64: "#7fb6d9", 88: "#cfe1f2"}
WIDTH = 0.2
table = Table("sm_split")
fig, ax = plt.subplots(figsize=(3.3, 2.15))
for i, (sms, shade) in enumerate(SHADES.items()):
    values = [[table.mean(s, "%s_%dsms_decode1" % (k, sms)) for s in table.sessions] for k in KERNELS]
    middle = [(min(v) + max(v)) / 2 for v in values]
    ax.bar([k + (i - 1.5) * WIDTH for k in range(len(KERNELS))], middle, WIDTH * 0.92, yerr=[max(v) - m for v, m in zip(values, middle)],
           color=shade, edgecolor="#08306b", linewidth=0.4, error_kw=dict(elinewidth=0.7, capsize=1.3, capthick=0.7), label="%d SMs" % sms, zorder=2)
ax.axhline(1, color="k", lw=0.7, ls="--", zorder=3)
ax.set_xticks(range(len(KERNELS)), KERNELS.values())
ax.tick_params(axis="x", length=0)
ax.set_ylabel("slowdown with decode")
ax.set_ylim(0, 3.1)
ax.legend(ncol=4, loc="upper center", fontsize=6.8, columnspacing=0.9, handlelength=1.0, handletextpad=0.4)
save(fig, "slowdown_vs_split")
