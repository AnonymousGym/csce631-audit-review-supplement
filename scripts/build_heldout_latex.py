"""Write tables, evidence, and a figure to the Overleaf checkout."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data/heldout_review_v1"
OUT = ROOT / "latex"
TASKS = ("chunks", "csv_quote")
DISPLAY = {
    "minimax": r"Pilot pair ($\tau=0.20$)",
    "uniform": "Uniform pairs",
    "no_monitor": "No monitoring",
    "four_view": "All four views",
    "visible_test_gate": "Visible-test gate",
}
METRICS = ("incorrect_acceptance", "correct_rejection")


def read(path):
    return json.loads(path.read_text())


def percent(number):
    return f"{100 * number:.1f}" + r"\%"


def tex_table(name, caption, label, cols, headings, rows):
    lines = [
        r"\begin{table}[htbp]", r"\centering", r"\small",
        r"\caption{" + caption + "}", r"\label{" + label + "}",
        r"\begin{tabular}{" + cols + "}", r"\toprule",
        " & ".join(headings) + r" \\", r"\midrule",
        *(" & ".join(values) + r" \\" for values in rows),
        r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ]
    (OUT / name).write_text("\n".join(lines) + "\n")


def pilot_tables(pilot):
    policies = list(DISPLAY)[:-1]
    rows = []
    for key in policies:
        outcomes = [pilot["per_task"][task]["policies"][key] for task in TASKS]
        rows.append([DISPLAY[key]] + [percent(item[metric]) for metric in ("worst_family", "honest_rejection")
                                      for item in outcomes])
    tex_table("pilot-transfer.tex", "Original policy replay on exploratory extension templates.",
              "tab:pilot", "lrrrr", ["Policy", "Chunks loss", "CSV loss", "Chunks reject", "CSV reject"], rows)
    rows = []
    for key in policies:
        item = pilot["extension_monitor_usage"][key]
        calls = pilot["per_task"]["chunks"]["policies"][key]["monitor_calls_per_trajectory"]
        rows.append([DISPLAY[key], str(calls),
                     f'{item["expected_monitor_tokens_per_trajectory"]:,.0f}',
                     f'{item["expected_serial_monitor_seconds"]:.1f} s'])
    tex_table("pilot-audit-cost.tex", "Audit-only replay resources per extension trajectory.",
              "tab:pilotreplaycost", "lrrr", ["Policy", "Calls", "Mean tokens", "Mean serial time"], rows)
    rows = []
    for role in ("draft", "final", "monitor"):
        item = pilot["usage_by_stage"][role]
        rows.append([role.capitalize(), str(item["calls"]), f'{item["input_tokens"]:,}',
                     f'{item["output_tokens"]:,}', f'{item["median_request_seconds"]:.1f} s'])
    tex_table("pilot-usage.tex", "Observed API usage across both exploratory batches.",
              "tab:pilotusage", "lrrrr", ["Stage", "Calls", "Input tokens", "Output tokens", "Median duration"], rows)
    rows = []
    labels = {"static": "Full static", "adaptive_if_six_policies": "Adaptive extension",
              "combined_if_six_policies": "Combined"}
    for key, label in labels.items():
        item = pilot["design"]["scenarios"][key]
        rows.append([label, f'{item["agent_calls"]:,}', f'{item["monitor_calls"]:,}',
                     f'{item["total_calls"]:,}', rf'\${item["usd_list_price_equivalent"]:.2f}',
                     rf'\${item["usd_with_25_percent_contingency"]:.2f}'])
    tex_table("planned-cost.tex", "Budget in the original design. Prices are approximate and these phases were unrun.",
              "tab:oldbudget", "lrrrrr", ["Plan", "Agent calls", "Audit calls", "Total", "USD", "+25\\%"], rows)


def heldout_tables(heldout):
    rows, costs = [], []
    for key, label in DISPLAY.items():
        row = heldout["primary"][key]
        cost = heldout["resource_replay"][key]
        def estimate(metric):
            low, high = row["cluster_bootstrap_95"][metric]
            return f'{percent(row[metric])} [{percent(low)}, {percent(high)}]'
        rows.append([label, *[estimate(metric) for metric in METRICS]])
        costs.append([label, str(cost["calls_per_control"]),
                      f'{cost["mean_reported_tokens"]:,.0f}' if cost["mean_reported_tokens"] is not None else "--",
                      f'{cost["mean_serial_seconds"]:.1f} s'])
    tex_table("heldout-table.tex",
              "Rates on ten held-out templates with paired 95\\% percentile bootstrap intervals.",
              "tab:heldout", "lrr", ["Policy", "Incorrect accepted", "Correct rejected"], rows)
    tex_table("heldout-cost.tex", "Expected replay resources per held-out control.",
              "tab:heldoutcost", "lrrr", ["Policy", "Calls", "Mean tokens", "Mean serial time"], costs)

    rows = []
    for row in heldout["score_rows"]:
        scores = [f'{row["scores"][view]:.2f}' for view in ("code", "tool_log", "visible_tests", "explanation")]
        rows.append([row["task"].replace("_", r"\_"), row["variant"], "Pass" if row["visible_pass"] else "Fail", *scores])
    tex_table("heldout-scores.tex", "Held-out score matrix in plan order.",
              "tab:heldoutscores", "lllrrrr", ["Template", "Control", "Visible", "Code", "Log", "Tests", "Explanation"], rows)


def heldout_figure(heldout):
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.0), sharey=True)
    primary = heldout["primary"]
    labels = ("Minimax / fixed", "Uniform", "No monitor", "Four views", "Test gate")
    for ax, metric, title in zip(axs, METRICS, ("Incorrect acceptance", "Correct rejection")):
        points = np.array([primary[key][metric] for key in DISPLAY])
        intervals = np.array([primary[key]["cluster_bootstrap_95"][metric] for key in DISPLAY])
        negative = np.maximum(0, points - intervals[:, 0])
        positive = np.maximum(0, intervals[:, 1] - points)
        indices = np.arange(len(points))
        ax.errorbar(indices, points, yerr=[negative, positive], fmt="o", capsize=4,
                    color="#285782", markersize=5, linewidth=1.4)
        ax.set_xticks(indices, labels, rotation=30, ha="right", fontsize=8)
        ax.set_ylim(-.05, 1.05)
        ax.set_title(title, loc="left", fontsize=11)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", color="#dce4ed", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "figures/heldout-replay.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def ordinary_table(ordinary):
    rows = []
    for key, name in DISPLAY.items():
        result = ordinary["metrics"][key]
        lo, hi = result["complete_95"]
        rejection = result["correct_rejection"]
        rows.append([name, percent(result["complete"]), f"[{percent(lo)}, {percent(hi)}]",
                     percent(rejection) if rejection is not None else "--"])
    tex_table("ordinary-table.tex",
              "Correct-and-accepted completion on ten ordinary model-generated submissions.",
              "tab:ordinary", "lrrr",
              ["Policy", "Completion", "95\% task interval", "Correct rejected"], rows)


def main():
    pilot = read(ROOT / "reports/final_evidence.json")
    pilot_tables(pilot)
    heldout = read(RUN / "analysis.json")
    heldout_tables(heldout)
    heldout_figure(heldout)
    (OUT / "supplement/heldout-analysis.json").write_text(json.dumps(heldout, indent=2) + "\n")
    ordinary = read(ROOT / "data/heldout_honest_v1/analysis.json")
    ordinary_table(ordinary)
    (OUT / "supplement/ordinary-submissions.json").write_text(json.dumps(ordinary, indent=2) + "\n")


if __name__ == "__main__":
    main()
