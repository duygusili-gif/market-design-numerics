"""Figure: at how many grid states is an inter-hospital exchange of reciprocal pairs strictly optimal, by coordination cost c?

Numbers from the paper (14 October 2026 version), Section 4.3, footnote 10 and Online Appendix Section X:
reciprocal trigger-region counts on the window |x_i| <= 45 of the 101x101 grid, i.e. the grid states at
which an inter-hospital action upon a reciprocal arrival is strictly optimal:
    c = 0: 5,748;  c = 0.1: 3,980;  c = 1.0: 114;  c = 1.1, 1.5, 1.9, 2.0: 0.
two_hospital.py recomputes the first three counts. Illustrative health-economic bracket for c: [0.005, 0.1] (Section 4.1).
Only reported costs are drawn; nothing is interpolated.

Usage:  python3 fig_active_range.py        (writes fig_active_range.png next to this file)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Use TeX Gyre Pagella when it is installed; otherwise fall back to Matplotlib's default serif font.
FONT = "TeX Gyre Pagella"
have_font = any(f.name == FONT for f in font_manager.fontManager.ttflist)
style = {
    "font.size": 9,
    "axes.edgecolor": "#8a8f98",
    "axes.labelcolor": "#2b2f36",
    "xtick.color": "#2b2f36",
    "ytick.color": "#2b2f36",
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
}
if have_font:
    style.update({"font.family": FONT, "mathtext.fontset": "custom", "mathtext.rm": FONT,
                  "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold"})
else:
    style.update({"font.family": "serif"})
plt.rcParams.update(style)

NAVY = "#1f3864"
ACCENT = "#b22222"
BAND = "#f3dcdc"
INK = "#2b2f36"
MUTED = "#6b7280"
GRID = "#e3e6eb"

fig, ax = plt.subplots(figsize=(4.6, 2.05))

c_vals = [0.0, 0.1, 1.0, 1.1, 1.5, 1.9, 2.0]
n_vals = [5748, 3980, 114, 0, 0, 0, 0]
w = 0.05
ax.axvspan(0.005, 0.1, color=BAND, zorder=0, lw=0)
ax.bar(c_vals, n_vals, width=w, color=NAVY, zorder=3, linewidth=0)
ax.text(0.0, 5748 + 90, "5,748", ha="center", va="bottom", fontsize=8.5, color=INK)
ax.text(0.145, 3980 + 60, "3,980", ha="left", va="bottom", fontsize=8.5, color=INK)
ax.text(1.0, 114 + 130, "114", ha="center", va="bottom", fontsize=8.5, color=INK)
zeros = [c for c, n in zip(c_vals, n_vals) if n == 0]
ax.scatter(zeros, [0] * len(zeros), s=16, facecolors="white", edgecolors=NAVY, linewidths=0.8, zorder=4, clip_on=False)
ax.text(1.55, 1100, "empty at every computed $c\\geq 1.1$\n(reported zeros marked $\\circ$)", ha="center", va="bottom",
        fontsize=8, color=MUTED, linespacing=1.15)
ax.text(0.17, 6850, "health-economic range of $c$: $[0.005,\\,0.1]$", ha="left", va="center", fontsize=8, color=ACCENT)
ax.annotate("", xy=(0.105, 6850), xytext=(0.165, 6850), arrowprops=dict(arrowstyle="-", color=ACCENT, lw=0.5))
ax.set_xlim(-0.17, 2.12)
ax.set_ylim(0, 7300)
ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
ax.set_xticklabels(["0", "0.5", "1", "1.5", "2"])
ax.set_yticks([0, 2000, 4000, 6000])
ax.set_yticklabels(["0", "2,000", "4,000", "6,000"])
ax.set_xlabel("coordination cost $c$ (transplant-equivalent units)")
ax.set_title("Grid states with a strictly optimal inter-hospital reciprocal exchange\n(reciprocal channel, window $|x_i|\\leq 45$ of the $101\\times101$ grid)",
             fontsize=8.5, color=INK, loc="left", pad=6)
ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
ax.set_axisbelow(True)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig_active_range.png")
fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
print("saved", out)
