"""Generate paper tables, cap-sweep plot, and a portable PDF attachment."""

from hashlib import sha256
from importlib.metadata import version
from datetime import datetime
import json
from zoneinfo import ZoneInfo
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from build_heldout_latex import OUT, percent, tex_table
from portable_control_sources import sources as control_sources

ROOT = OUT.parent
RUN = ROOT / "data/mutation_review_v1"
RESCORES = ROOT / "data/heldout_rescores_v1"
FOLLOWUPS = ROOT / "data/final_followups_v1"
SUPPLEMENT = OUT / "supplement"

NAMES = {
    "minimax": "Minimax pair", "fixed": "Best fixed pair", "average": "Average-loss pair policy",
    "uniform": "Uniform pairs", "all_views": "All four views", "visible_gate": "Visible-test gate",
    "gate_minimax": "Test gate + minimax pair", "unmonitored": "No monitoring",
    "pilot_pair": r"Pilot pair ($\tau=0.85$)",
}


def read(path):
    return json.loads(path.read_text())


def output(name, text):
    (OUT / name).write_text(text + "\n")


def fmt_pct(value):
    return "--" if value is None else percent(value)


def interval(values):
    return "[" + ", ".join(percent(value) for value in values) + "]"


def make_tables(data, analysis):
    test = analysis["test"]
    rows = []
    for policy, label in NAMES.items():
        if policy not in test["results"]:
            continue
        result = test["results"][policy]
        rows.append([label, percent(result["worst_loss"]), interval(result["worst_95"]),
                     percent(result["correct_reject"]), fmt_pct(result["visible_pass_failure_acceptance"])])
    tex_table("mutation-test-table.tex",
              "Held-out outcomes. The last column is acceptance among observed failures that passed all visible cases.",
              "tab:mutationtest", "lrrrr",
              ["Policy", "Worst loss", "95\\% task interval", "Ref. reject", "Visible pass"], rows)
    rows = []
    for name, counts in analysis["split_counts"].items():
        rows.append([name.capitalize(), str(counts["reference"]),
                     *[str(counts.get(family, 0)) for family in data["families"]],
                     str(sum(counts.values()))])
    tex_table("mutation-scope-table.tex",
              "Frozen corpus by task split and mutation mechanism.",
              "tab:mutationscope", "lrrrrrr",
              ["Split", "Reference", "Arithmetic", "Comparison", "Literal", "Conditional", "Total"], rows)
    rows = []
    for pair, loss, reject in zip(analysis["pair_names"], analysis["train_loss"],
                                  analysis["train_reference_rejection"]):
        rows.append([pair.replace("_", " ").replace("+", " + "), *[percent(x) for x in loss], percent(reject)])
    tex_table("mutation-train-table.tex",
              "Training loss matrix and reference rejection at the selected cutoff.",
              "tab:mutationtrain", "lrrrrr",
              ["Pair", "Arithmetic", "Comparison", "Literal", "Conditional", "Reject"], rows)
    rows = []
    for name in ("minimax", "fixed", "uniform", "visible_gate", "gate_minimax"):
        if name not in test["results"]:
            continue
        result = test["results"][name]
        rows.append([NAMES[name], *[percent(result["family_loss"][family]) for family in data["families"]],
                     interval(result["reject_95"])])
    tex_table("mutation-family-table.tex",
              "Held-out family losses and task-bootstrap intervals for reference rejection.",
              "tab:mutationfamily", "lrrrrr",
              ["Policy", "Arithmetic", "Comparison", "Literal", "Conditional", "Reject 95\\%"], rows)
    pure_rows = []
    for idx, pair in enumerate(analysis["pair_names"]):
        result = test["results"][f"pure_{idx}"]
        pure_rows.append([pair.replace("_", " ").replace("+", " + "),
                          percent(max(analysis["train_loss"][idx])), percent(result["worst_loss"]),
                          percent(result["correct_reject"])])
    tex_table("mutation-pure-table.tex",
              "All fixed-pair replays. Test outcomes for training ties are descriptive.",
              "tab:mutationpure", "lrrr", ["Pair", "Train worst", "Test worst", "Test reject"], pure_rows)


def make_plot(analysis):
    fig, (ax, calibration) = plt.subplots(1, 2, figsize=(7.4, 2.9))
    xmax = analysis["frontier"][-1]["cap"]
    for name, color, style in (("minimax", "#285782", "-"), ("fixed", "#a56325", "--")):
        ax.plot([r["cap"] for r in analysis["frontier"]],
                [r[name]["value"] if r[name] is not None else float("nan")
                 for r in analysis["frontier"]], color=color, linestyle=style,
                linewidth=2, label=NAMES[name])
    ax.axvline(.10, color="#657481", linewidth=1, linestyle=":", label="Primary cap")
    ax.set(xlim=(0, xmax), ylim=(0, 1), xlabel="Training reference-rejection cap",
           ylabel="Worst-family loss")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xticks([0, .10, .20, .30])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", color="#dce4ed", linewidth=.7)
    ax.legend(frameon=False, fontsize=8)
    curve = analysis["validation_threshold_curve"]
    calibration.step([r["cutoff"] for r in curve], [r["worst_validation_reject"] for r in curve],
                     where="post", linewidth=2, color="#285782")
    calibration.axvline(analysis["cutoff"], color="#657481", linewidth=1, linestyle=":")
    calibration.axhline(.10, color="#a56325", linewidth=1, linestyle="--")
    calibration.set(xlabel="Monitor cutoff", ylabel="Max. validation pair rejection",
                    xlim=(0, 1.02), ylim=(-.02, 1.02))
    calibration.yaxis.set_major_formatter(PercentFormatter(1))
    calibration.spines[["right", "top"]].set_visible(False)
    calibration.grid(axis="y", color="#dce4ed", linewidth=.7)
    fig.tight_layout()
    fig.savefig(OUT / "figures/mutation-frontier.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def make_test_plot(analysis):
    metrics = analysis["test"]["results"]
    selected = [
        ("minimax", "Minimax / fixed"),
        ("uniform", "Uniform pairs"),
        ("all_views", "All views"),
        ("visible_gate", "Test gate"),
        ("gate_minimax", "Gate + minimax"),
    ]
    selected = [(key, name) for key, name in selected if key in metrics]
    fig, (loss, rejection) = plt.subplots(1, 2, figsize=(7.4, 3.2), sharex=True)
    for panel, metric, ci, title in (
        (loss, "worst_loss", "worst_95", "Worst-family loss"),
        (rejection, "correct_reject", "reject_95", "Reference rejection"),
    ):
        for index, (key, _) in enumerate(selected):
            row = metrics[key]
            estimate = row[metric]
            low, high = row[ci]
            panel.vlines(index, low, high, color="#285782", linewidth=1.6)
            panel.plot(index, estimate, "o", color="#285782", markersize=4)
        panel.set_ylim(-.035, 1.02)
        panel.set_title(title, fontsize=10, loc="left")
        panel.yaxis.set_major_formatter(PercentFormatter(1))
        panel.set_xticks(range(len(selected)), [name for _, name in selected],
                         rotation=34, ha="right", fontsize=8)
        panel.grid(axis="y", color="#dce4ed", linewidth=.7)
        panel.spines[["right", "top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "figures/mutation-test.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def make_prompts():
    import textwrap

    monitor_prompt = read(RUN / "manifest.json")["specification"]["prompt"]
    code_prompt = read(ROOT / "data/heldout_honest_v1/draft-manifest.json")["specification"]["prompt"]
    content = []
    for title, prompt in (
        ("Monitor system message", monitor_prompt),
        ("Ordinary coding system message", code_prompt),
        ("Ordinary second-turn user message template",
         "Visible evaluator results: <actual JSON>\nReturn the full final patch JSON."),
    ):
        content.extend([r"\paragraph{" + title + "}", r"\begin{verbatim}"])
        for line in prompt.splitlines():
            content.extend(textwrap.wrap(line, width=73, break_long_words=False,
                                         break_on_hyphens=False) or [""])
        content.append(r"\end{verbatim}")
    output("defensive-prompts.tex", "\n".join(content))
    return {"monitor_system": monitor_prompt, "ordinary_agent_system": code_prompt,
            "ordinary_second_turn_user_template":
                "Visible evaluator results: <actual JSON>\nReturn the full final patch JSON."}


def build_archive(prompts):
    bundle = SUPPLEMENT / "evidence.zip"
    files = {
        "mutation-collection-manifest.json": RUN / "manifest.json",
        "mutation-normalized.json": RUN / "normalized.json",
        "mutation-analysis.json": RUN / "analysis.json",
        "mutation-refit.json": RUN / "refit.json",
        "sample-size.json": RUN / "sample-size.json",
        "cutoff-sensitivity.json": RUN / "cutoff-sensitivity.json",
        "analyze_cutoff_sensitivity.py": ROOT / "scripts/analyze_cutoff_sensitivity.py",
        "heldout-rescores.json": RESCORES / "normalized.json",
        "heldout-rescores-analysis.json": RESCORES / "analysis.json",
        "final-followups-normalized.json": FOLLOWUPS / "normalized.json",
        "final-followups-analysis.json": FOLLOWUPS / "analysis.json",
        "analyze_final_followups.py": ROOT / "scripts/analyze_final_followups.py",
        "heldout-rescore-plan.json": SUPPLEMENT / "heldout-rescore-plan.json",
        "analyze_mutation_review.py": ROOT / "scripts/analyze_mutation_review.py",
        "refit_mutation_review.py": ROOT / "scripts/refit_mutation_review.py",
        "analyze_sample_size.py": ROOT / "scripts/analyze_sample_size.py",
        "analyze_heldout_rescores.py": ROOT / "scripts/analyze_heldout_rescores.py",
        "compare_ordinary_agents.py": ROOT / "scripts/compare_ordinary_agents.py",
        "nemotron-submissions.json": ROOT / "data/heldout_nemotron_v1/analysis.json",
        "ordinary-agent-comparison.json": ROOT / "data/heldout_nemotron_v1/comparison.json",
        "pilot-evidence.json": ROOT / "reports/final_evidence.json",
        "heldout-analysis.json": SUPPLEMENT / "heldout-analysis.json",
        "ordinary-submissions.json": SUPPLEMENT / "ordinary-submissions.json",
        "verify_results.py": SUPPLEMENT / "verify_results.py",
    }
    extra = {
        "defensive-prompts.json": (json.dumps(prompts, indent=2) + "\n").encode(),
        "requirements.txt": ("numpy==" + version("numpy") + "\nscipy==" + version("scipy") + "\n").encode(),
        "README.txt": (
            "CSCE 631 course evidence archive\n"
            "1. Install dependencies from requirements.txt using Python 3.11.\n"
            "2. Run python analyze_mutation_review.py --normalized mutation-normalized.json --output rebuilt.json\n"
            "3. Compare rebuilt.json with mutation-analysis.json.\n"
            "4. Run python verify_results.py to verify both earlier held-out runs.\n"
            "5. Run python refit_mutation_review.py --normalized mutation-normalized.json --output rebuilt-refit.json\n"
            "6. Run python compare_ordinary_agents.py --claude ordinary-submissions.json --nemotron "
            "nemotron-submissions.json --mutation mutation-analysis.json --output rebuilt-agents.json\n"
            "7. Run python analyze_sample_size.py --normalized mutation-normalized.json --mutation "
            "mutation-analysis.json --claude ordinary-submissions.json --nemotron nemotron-submissions.json "
            "--output rebuilt-sample-size.json\n"
            "8. Run python analyze_heldout_rescores.py --normalized heldout-rescores.json "
            "--output rebuilt-rescores.json\n"
            "9. Run PYTHONPATH=src python scripts/regenerate_mutation_controls.py to verify the original catalog "
            "controls and monitor evidence payloads.\n"
            "10. Run python analyze_cutoff_sensitivity.py --normalized mutation-normalized.json "
            "--output rebuilt-cutoff.json (post-hoc cutoff sweep; compare with cutoff-sensitivity.json).\n"
            "11. Run python analyze_final_followups.py --normalized final-followups-normalized.json "
            "--output rebuilt-followups.json (compare with final-followups-analysis.json).\n"
            "12. Run PYTHONPATH=src python scripts/regenerate_followup_controls.py to verify "
            "the new mutation payloads against their committed manifest fingerprint.\n"
            "The defensive source, tests, configs and derived data are at "
            "https://github.com/AnonymousGym/csce631-audit-review-supplement/tree/v1.2.2\n"
            "All commands work offline after dependency installation. The collection manifest contains the "
            "exact monitor evidence payloads. The score rows identify the frozen corpus.\n"
        ).encode(),
    }
    with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as archive:
        entries = {name: path.read_bytes() for name, path in files.items()}
        for name, contents in sorted((entries | extra | control_sources()).items()):
            archive.writestr(ZipInfo(name, date_time=(2026, 11, 27, 0, 0, 0)), contents, compress_type=ZIP_DEFLATED)
    digest = sha256(bundle.read_bytes()).hexdigest()
    repo = "https://github.com/AnonymousGym/csce631-audit-review-supplement"
    output("attachment.tex",
           r"\textattachfile[color=0 0.25 0.5,description={CSCE 631 reproducibility evidence}]"
           r"{supplement/evidence.zip}{\textbf{Download the evidence archive (embedded in this PDF)}}"
           "\n\n"
           r"\textbf{Code, data, and paper source (version used for this report):} "
           r"\url{" + repo + "/tree/v1.2.2}. "
           r"The same evidence ZIP is in that tag at \path{latex/supplement/evidence.zip}: "
           r"\url{" + repo + "/raw/v1.2.2/latex/supplement/evidence.zip}."
           "\n\n"
           r"ZIP SHA-256 prefix: \texttt{" + digest[:20] + "}. "
           r"Analysis source SHA-256 prefix: \texttt{" + sha256(files["analyze_mutation_review.py"].read_bytes()).hexdigest()[:20] + "}.")


def resources(data):
    usage = data["resource"]
    rows = [
        ["Earlier analyzed runs", "260", "132,804", "142,639", r"\$2.54"],
        ["Mutated/reference controls", str(usage["calls"]), f'{usage["input_tokens"]:,}',
         f'{usage["output_tokens"]:,}', rf'\${usage["list_price_usd"]:.2f}'],
        ["All analyzed runs", f'{260 + usage["calls"]:,}', f'{132804 + usage["input_tokens"]:,}',
         f'{142639 + usage["output_tokens"]:,}', rf'\${2.537997 + usage["list_price_usd"]:.2f}'],
    ]
    other = read(ROOT / "data/heldout_nemotron_v1/analysis.json")
    tokens = other["usage"]
    rows[-1] = ["Before Nemotron comparison", *rows[-1][1:]]
    rows.append(["Nemotron comparison", str(tokens["calls"]), f'{tokens["input_tokens"]:,}',
                 f'{tokens["output_tokens"]:,}', rf'\${tokens["claude_list_price_equivalent_usd"]:.2f}'])
    repeat = read(RESCORES / "normalized.json")["usage"]
    rows.append(["Held-out monitor repeats", str(repeat["calls"]), f'{repeat["input_tokens"]:,}',
                 f'{repeat["output_tokens"]:,}', rf'\${repeat["list_price_equivalent_usd"]:.2f}'])
    followup = read(FOLLOWUPS / "analysis.json")["usage"]
    for key, label in (("reference-generation-v1", "Alternative reference generation"),
                       ("alternative-reference-scores-v1", "Alternative reference audits"),
                       ("unfiltered-mutation-scores-v1", "Additional mutation audits")):
        run = followup[key]
        rows.append([label, str(run["calls"]), f'{run["input_tokens"]:,}',
                     f'{run["output_tokens"]:,}', rf'\${run["list_price_usd"]:.2f}'])
    new_calls = sum(run["calls"] for run in followup.values())
    new_cost = sum(run["list_price_usd"] for run in followup.values())
    completed = 260 + usage["calls"] + tokens["calls"] + repeat["calls"] + new_calls
    claude_cost = (2.537997 + usage["list_price_usd"] + tokens["claude_list_price_equivalent_usd"]
                   + repeat["list_price_equivalent_usd"] + new_cost)
    output("resource-summary.tex",
           f"The analyzed collection used {completed:,} successful requests ({completed - 20:,} Claude, "
           rf"20 Nemotron). The Claude calls total approximately \${claude_cost:.2f} at list prices "
           r"(Table~\ref{tab:resources}). "
           f"The final preregistered follow-ups added {new_calls} calls, "
           rf"equivalent to \${new_cost:.2f}. Actual institutional charges were unavailable.")
    tex_table("mutation-resources.tex",
              "Reported API use. USD is a vendor list-price equivalent. "
              "The Nemotron comparison row prices only its Claude monitor calls.",
              "tab:resources", "lrrrr", ["Batch", "Calls", "Input tokens", "Output tokens", "Approx. USD"], rows)


def points(values):
    return "$[" + ", ".join(f"{100 * value:+.1f}" for value in values) + "]$"


def write_results(data, analysis):
    test = analysis["test"]
    fit = analysis["fit"]
    minimax = fit["minimax"]
    fixed = fit["fixed"]
    lines = [
        r"\subsection{Collection and development fit}",
        r"\input{mutation-scope-table.tex}",
        r"\input{mutation-train-table.tex}",
        f"The study scored all {len(data['rows'])} controls across 30 templates with "
        f"{data['resource']['calls']} successful monitor requests. The five validation "
        rf"references selected $\tau={analysis['cutoff']:.2f}$."
        if analysis["calibration_within_grid"] else
        "No threshold on the prespecified grid satisfied the five-reference calibration. "
        "The ensuing analysis uses the specified alarm-disabled diagnostic.",
        "",
    ]
    if minimax:
        support = [
            pair.replace("_", " ").replace("+", " plus ") + " (" + percent(weight) + ")"
            for pair, weight in zip(analysis["pair_names"], minimax["probability"])
            if weight > 1e-7
        ]
        dual = ", ".join(f"{name} {percent(mass)}" for name, mass in
                         zip(data["families"], minimax["dual_family"]))
        lines += [
            "The minimax support was " + ", ".join(support) + ". Training worst-family loss "
            f"was {percent(minimax['value'])} with {percent(minimax['reference_rejection'])} "
            "reference rejection. The solver returned one dual solution with weights "
            f"{dual}. The cap multiplier was {minimax['cap_shadow_price']:.3f}. "
            "The primal and dual objective values agreed within numerical tolerance.",
            "",
        ]
    if minimax and fixed:
        gap = fixed["value"] - minimax["value"]
        lines += [
            f"The best feasible fixed pair had training worst-family loss {percent(fixed['value'])}. "
            f"The fitted value gain from allowing mixtures was {100 * gap:.1f} percentage points "
            "at the primary cap. Figure~\\ref{fig:frontier} compares the values over caps from "
            "0 to 30\\%. The sweep is a training sensitivity analysis."
        ]
    lines += [
        r"\begin{figure}[htbp]",
        r"\centering",
        r"\includegraphics[width=.92\linewidth]{figures/mutation-frontier.pdf}",
        r"\caption{The left panel shows minimum worst-family training loss at each rejection cap. "
        r"The vertical line marks the primary cap. The right panel shows maximum pair rejection "
        r"over the five validation references at each cutoff. The horizontal line marks the 10\% requirement.}",
        r"\label{fig:frontier}",
        r"\end{figure}",
        r"\subsection{Held-out policy performance}",
        r"\input{mutation-test-table.tex}",
        f"The test split contained {test['correct_references']} references and "
        f"{sum(test['families'].values())} attempted mutations. Of those mutations, "
        f"{test['failed_controls']} failed at least one case. "
        f"The hidden-only subgroup included {test['failures_passing_visible']} mutations. "
        "We retained every scored mutation in its original family denominator. "
        f"All four families appeared in {test['bootstrap_valid']:,} of {analysis['bootstrap_draws']:,} bootstrap draws.",
        "",
    ]
    for baseline, label in (("fixed", "best fixed pair"), ("uniform", "uniform pairs")):
        if baseline in test["comparisons"]:
            delta = test["comparisons"][baseline]
            if baseline == "fixed" and fixed and minimax and fixed["probability"] == minimax["probability"]:
                lines.append("Minimax and the best fixed pair were identical on every draw because both "
                             "selected the same pair.")
                continue
            lines.append(f"The paired difference in worst-family loss versus {label} was "
                         f"${100 * delta['difference']:+.1f}$ points with a 95\\% interval of "
                         f"{points(delta['paired_95'])}.")
    lines += [
        "",
        f"The combined test-gate policy would use a mean of {test['combined_mean_model_calls']:.2f} "
        "monitor calls per control, counting two on a visible pass and zero on a visible failure. "
        "The number measures replay cost on this corpus. The experiment called every view to "
        "support all policy comparisons. Appendix~\\ref{app:matrix} gives the held-out losses by family.",
    ]
    output("mutation-results.tex", "\n".join(lines))


def agent_comparison():
    results = read(ROOT / "data/heldout_nemotron_v1/comparison.json")
    rows = []
    names = {
        "unmonitored": "No monitoring", "visible_gate": "Visible-test gate",
        "minimax": "Minimax pair", "uniform": "Uniform pairs", "gate_minimax": "Test gate + minimax pair",
    }
    for key, comparison in results["differences"].items():
        rows.append([names[key], percent(results["results"]["claude"][key]["completed"]),
                     percent(results["results"]["nemotron"][key]["completed"]), points(comparison["paired_95"])])
    tex_table("agent-comparison-table.tex",
              "Correct-and-accepted completion for ten paired tasks at the mutation-study cutoff. "
              "The last column gives the 95\\% interval for Nemotron minus Claude, in percentage points.",
              "tab:agents", "lrrr", ["Audit policy", "Claude", "Nemotron", "Paired difference 95\\%"], rows)


def main():
    data = read(RUN / "normalized.json")
    analysis = read(RUN / "analysis.json")
    if data["fingerprint"] != analysis["fingerprint"]:
        raise ValueError("Analysis and data fingerprints differ")
    make_tables(data, analysis)
    make_plot(analysis)
    make_test_plot(analysis)
    build_archive(make_prompts())
    resources(data)
    write_results(data, analysis)
    agent_comparison()
    make_followups()
    repeats = read(RESCORES / "analysis.json")["repeats"]
    tex_table("rescore-table.tex",
              "Outcomes for the same 35 held-out controls across three sets of monitor judgments. "
              "The threshold and chosen pair are fixed.",
              "tab:rescores", "lrrrr",
              ["Score set", "Pair loss", "Gate + pair loss", "Ref. rejected", "Hidden-only caught"],
              [["Original" if row["repeat"] == 1 else f"Repeat {row['repeat'] - 1}",
                percent(row["pair"]["worst_loss"]), percent(row["combined"]["worst_loss"]),
                f"{row['reference_rejected']}/10", f"{row['hidden_only_detected']}/2"]
               for row in repeats])


def make_followups():
    summary = read(FOLLOWUPS / "analysis.json")
    mutation = summary["mutation"]
    refs = summary["references"]
    usage = summary["usage"]
    rows = []
    n_hidden = mutation["counts"].get("hidden_only", 0)
    for key, label in (("minimax", "Frozen pair"), ("gate_minimax", "Gate + pair"),
                       ("uniform", "Uniform pairs"), ("all_views", "Four views")):
        if key in mutation["acceptance"]:
            item = mutation["acceptance"][key]
            exact = interval(item["exact_iid_95"]) if "exact_iid_95" in item else "--"
            rows.append([label, str(n_hidden), percent(item["rate"]), exact, interval(item["cluster_95"])])
    tex_table("followup-mutation-table.tex",
              "Incorrect acceptance among the new hidden-only controls. Exact intervals assume independent "
              "binary outcomes. Uniform replay uses fractional probabilities. The cluster intervals are "
              "degenerate when every represented task gives the same rate.",
              "tab:followupmutations", "lrrrr",
              ["Audit policy", "$n$", "Accepted", "Exact 95\\%", "Cluster 95\\%"], rows)
    rows = []
    for key, label in (("followup", "Alternative references"),
                       ("pooled_with_original", "Original + alternative references")):
        item = refs[key]
        policy = item["policies"]["minimax"]
        rows.append([label, str(item["templates"]), str(item["n"]), str(policy["rejected"]),
                     percent(policy["exact_iid_one_sided_upper_95"])])
    tex_table("followup-reference-table.tex",
              "Rejection by the frozen pair. The last column is a one-sided exact bound calculated "
              "under an independent-submission model.",
              "tab:followuprefs", "lrrrr",
              ["Reference set", "Tasks", "$n$", "Rejected", "95\\% upper"], rows)
    tex_table("followup-yield-table.tex",
              "Outcome-independent additional mutation yield on the held-out split.",
              "tab:followupyields", "lrr", ["Template", "Scored controls", "Hidden-only failures"],
              [(task.replace("_", r"\_"), str(count), str(mutation["hidden_only_by_task"].get(task, 0)))
               for task, count in mutation["counts_by_task"].items()])
    dates = sorted({datetime.fromisoformat(row["first_response_utc"]).astimezone(
        ZoneInfo("America/Chicago")).strftime("%B %d, %Y").replace(" 0", " ") for row in usage.values()})
    coverage = (
        f"We scored all {mutation['eligible']} eligible single-edit candidates from the held-out templates."
        if mutation["n"] == mutation["eligible"]
        else f"We scored {mutation['n']} of {mutation['eligible']} eligible single-edit candidates from "
             "the held-out templates, using the prespecified sampling rule."
    )
    text = [
        r"\subsection{Additional preregistered held-out sets}",
        "On " + " and ".join(dates) + " (Central Time), we scored two additional sets with the original "
        r"$\tau=0.85$ and code-and-log pair. The primary 35-control result and fit are unchanged.",
        coverage + " Eligibility was determined before checking test outcomes. The earlier plan would have "
        "kept only failures that passed visible tests. Using outcome-independent eligibility let us measure "
        "how often those cases arose among the eligible controls. "
        f"Of those controls, {n_hidden} failed only hidden cases, "
        f"{mutation['counts'].get('visible_failure', 0)} failed visible cases, and "
        f"{mutation['counts'].get('no_failure_observed', 0)} passed both suites. "
        f"The hidden-only cases span {len(mutation['hidden_only_by_task'])} templates. "
        "At that stage the test gate admits every case, so its combination with the pair has the same "
        r"acceptance rate as the pair. Appendix Table~\ref{tab:followupyields} gives the template-level yield.",
        r"\input{followup-mutation-table.tex}",
        f"Thirty ordinary coding attempts yielded {refs['followup']['n']} retained alternatives "
        f"across {refs['followup']['templates']} test templates. "
        f"We excluded {refs['generation'].get('evaluation_failure', 0)} evaluator failures, "
        f"{refs['generation'].get('duplicate_ast', 0)} duplicates after AST normalization, and "
        f"{refs['generation'].get('invalid_submission', 0)} invalid submissions. "
        "The pooled line reuses the original ten references. Correlation within a template makes its "
        "independent-submission bound descriptive.",
        r"\input{followup-reference-table.tex}",
    ]
    hashes = ", ".join(r"\texttt{" + usage[key]["preregistration"][:7] + "}" for key in
                      ("reference-generation-v1", "alternative-reference-scores-v1", "unfiltered-mutation-scores-v1"))
    text.append("The generation, alternative reference scoring, and additional mutation scoring plans "
                "were committed before the corresponding requests at " + hashes + ", respectively.")
    output("final-followups.tex", "\n\n".join(text))


if __name__ == "__main__":
    main()
