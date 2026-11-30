"""Slide figures, generated from the frozen analysis JSON (run from project/)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#b3b3b3", "#191919", "#666666"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans"})
A = json.load(open("data/mutation_review_v1/analysis.json"))["test"]["results"]
C = json.load(open("data/mutation_review_v1/cutoff-sensitivity.json"))

# 1. Held-out worst-family loss by policy
rows = [("No monitoring", "unmonitored"), ("Uniform pairs", "uniform"), ("All four views", "all_views"),
        ("Minimax = best fixed", "minimax"), ("Visible-test gate", "visible_gate"),
        ("Gate + minimax pair", "gate_minimax")]
fig, ax = plt.subplots(figsize=(7.6, 3.5))
for y, (label, key) in enumerate(reversed(rows)):
    r = A[key]; lo, hi = r["worst_95"]; v = r["worst_loss"]
    color = BLUE if key in ("minimax", "gate_minimax") else GRAY
    ax.plot([100 * lo, 100 * hi], [y, y], color=color, lw=2, solid_capstyle="round")
    ax.plot(100 * v, y, "o", ms=10, color=color, mec="white", mew=2)
    ax.text(100 * v, y + 0.28, f"{100 * v:.1f}%", ha="center", va="bottom", fontsize=12, color=INK)
    ax.text(107, y, f"{100 * r['correct_reject']:.0f}%", va="center", fontsize=12, color=INK)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for l, _ in reversed(rows)], color=INK)
ax.set_xlim(0, 114); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.set_ylim(-0.5, len(rows) + 0.5); ax.text(107, len(rows) - 0.1, "Ref.\nrejected", ha="center", va="bottom", fontsize=11, color=INK2)
ax.set_xlabel("Held-out worst-family incorrect acceptance (95% CI)")
ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.tight_layout(); fig.savefig("presentation/figures/heldout-policies.pdf"); plt.close(fig)

# 2. Cutoff trade-off (two single-axis panels)
sw = [e for e in C["sweep"] if e["train_feasible"]]
tau = [e["cutoff"] for e in sw]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.3))
series = [("Uniform", "uniform", GRAY), ("Minimax pair", "minimax", BLUE), ("Gate + minimax", "gate_minimax", ORANGE)]
for name, key, color in series:
    vals = [100 * e["test"][key]["worst_loss"] for e in sw]
    a1.plot(tau, vals, color=color, lw=2, marker="o", ms=5, mec="white")
    x, y = {"uniform": (0.52, 57), "minimax": (0.86, 50), "gate_minimax": (0.40, 7)}[key]
    a1.text(x, y, name, color=INK, fontsize=11, va="bottom")
a1.set_title("Held-out worst-family loss", fontsize=12, color=INK, loc="left")
rej = [100 * e["test"]["minimax"]["correct_reject"] for e in sw]
a2.plot(tau, rej, color=BLUE, lw=2, marker="o", ms=5, mec="white")
a2.set_title("Held-out refs rejected (minimax)", fontsize=12, color=INK, loc="left")
for a in (a1, a2):
    a.axvline(0.85, color=INK2, lw=1, ls=":")
    a.set_xlabel("Monitor cutoff τ"); a.set_ylim(-3, 105)
    a.set_yticks([0, 25, 50, 75, 100]); a.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    a.grid(axis="y", color="#eeeeee"); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
a1.set_xlim(0.33, 1.02); a2.set_xlim(0.33, 1.02); a2.set_ylim(-3, 50); a2.set_yticks([0, 10, 20, 30, 40]); a2.set_yticklabels(["0%", "10%", "20%", "30%", "40%"])
a1.text(0.835, 98, "primary τ", ha="right", fontsize=10, color=INK2); a2.text(0.835, 46, "primary τ", ha="right", fontsize=10, color=INK2)
fig.tight_layout(); fig.savefig("presentation/figures/cutoff-tradeoff.pdf"); plt.close(fig)
print("ok")
