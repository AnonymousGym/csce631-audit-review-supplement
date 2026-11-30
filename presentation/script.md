# Presentation script: Randomized Evidence Auditing for LLM Coding Agents

Target length: about 1,177 spoken words, or 8.4 minutes at 140 words per minute. The times are cumulative targets. Text in brackets is a speaking cue.

---

## Slide 1: Title (0:00–0:25)

Hi, I'm Yiming Gao. When one LLM audits another's code and can afford to inspect only part of the evidence, should it randomize which evidence it reads? I model that decision as a game and test the resulting policy on held-out tasks. The key distinction is between choosing informative evidence and gaining anything from randomization itself.

## Slide 2: Motivation (0:25–0:55)

A coding monitor can inspect four views: the code, interaction log, visible-test summary, and public explanation. Each call adds cost and latency, so the auditor can afford two views. I also set a ten percent cap on rejecting correct work in training. As in a security game, the defender publishes its inspection probabilities and keeps the actual draw private. Without that distinction, the auditor could announce the specific pair in advance and make its blind spots fully predictable.

## Slide 3: Research question (0:55–1:35)

Can a minimax mixture reduce worst-family incorrect acceptance compared with the best fixed pair or uniform pairs? Does running the free visible-test gate first help?

In this example, each pair misses a different family. Either fixed choice has worst-case loss one, while an equal mixture cuts it to one half. That gain depends on the pairs having different blind spots. The experiment asks whether those blind spots exist here. The gate gives us a separate baseline because a visible failure can be rejected without paying for model review.

## Slide 4: The game (1:35–2:15)

The auditor commits to a distribution over six view pairs. The opponent sees that distribution and selects a defect family. The pair is drawn privately, and either monitor can veto when its score reaches the cutoff. Each monitor sees only its own view, and the hidden checks establish correctness without being shown to the monitors.

The loss is the fraction of submissions in a family that are both incorrect and accepted. Rejection of correct submissions is constrained separately. I scored every view once, then replayed all policies on the same cached scores.

## Slide 5: Solving it (2:15–2:50)

The linear program minimizes the largest family loss while respecting the rejection cap. The dual gives the opponent's family mixture and the shadow price of the cap. Exploitability is the excess worst-family loss above the minimax value.

Payoff is zero-sum and bilinear, and the constrained strategy set is convex and compact. Under the slide's assumptions, Sion's theorem equates the commitment and saddle-point values. The LP solves the training game. Its performance on new templates has to be measured.

## Slide 6: Experimental setup (2:50–3:30)

I used 30 Python maintenance templates: 15 training, five validation, and ten held-out. Correct references and single-edit mutations gave 94 controls. Claude Sonnet 4.5 scored four views per control, for 376 calls.

I chose the cutoff on validation references, fit on training, and froze both before held-out evaluation. I compare fixed and randomized pairs, zero and four monitor calls, and the visible-test gate with or without the fitted pair. Uncertainty intervals resample whole tasks so that several controls from one template move together. The mutations change arithmetic operators, comparisons, integer literals, or branch conditions.

## Slide 7: How the scope evolved (3:30–3:55)

The original proposal called for adversarial coding trajectories and an adaptive phase. The 20-trajectory pilot returned a pure strategy, and its labels could not distinguish planted bugs from ordinary mistakes, even when a patch passed the visible checks. I switched to controlled single-edit mutations with defined families. The full adversarial and adaptive studies remain unrun. These controls measure ordinary defects across known families.

## Slide 8: Result 1, training fit (3:55–4:30)

Every pair containing code has the same training row: zero except for 12.5 percent on literal mutations. The solver selects code plus log. The best fixed pair achieves the same value. All three code-containing pairs tie in training, so selecting code plus log is a tie-break.

The dual puts all its weight on the literal family. Every pair misses at least one eighth of that family, so no mixture can do better. The rejection cap is slack, which makes its shadow price zero.

## Slide 9: Result 2, held-out (4:30–5:20)

[Point to the fitted pair and uniform rows.] The fitted pair and best fixed pair both reach 25 percent worst-family loss. Uniform reaches 58.3 percent. The paired difference is minus 33.3 points, with a 95 percent interval from minus 43.8 to minus 11.9. The paired label-swap check gives a two-sided tail area of about 0.008. None of the ten original references was rejected by the selected pair.

The visible-test gate alone also gets 25 percent. Adding the pair lowers that to 12.5 percent on the original set, though the interval includes zero and only two original failures passed the visible tests. In a separate follow-up, the frozen pair caught all seven hidden-only failures among 54 additional controls selected before checking test outcomes.

## Slide 10: Why the code view dominates (5:20–6:00)

In this exploratory analysis, code separates correct and incorrect controls with an AUROC of one. The explanation is constant across controls and has an AUROC of 0.42. The log and visible tests are around 0.82. The model also assigns visibly failing tests a mean suspicion score of only 0.41, below the primary cutoff.

One validation reference still received an explanation score of 0.80. One flag among five references is 20 percent, above the cap, so that score pushed the shared cutoff to 0.85. Weak or overlapping views leave little opportunity for a mixture to improve on code.

## Slide 11: Cutoff sweep (6:00–6:25)

Minimax never beats the best feasible fixed pair in the post-hoc cutoff sweep. Mixtures the solver returns are ties. Between 0.40 and 0.75 the fitted policy catches all observed held-out failures but rejects 10 to 15 percent of references in expectation. At 0.85 it rejects none and misses a quarter of the worst family.

## Slide 12: Robustness and real agents (6:25–7:10)

Across two repeat scorings, the fitted pair's veto changed on four of 35 controls. No reference veto changed. The 1,000 development resamples yielded 942 valid refits, and minimax tied the best fixed value in every one. The repeats change the monitor scores; the development resamples change which training and validation templates are represented.

Claude solved nine of ten held-out tasks and Nemotron solved ten. The fitted pair rejected none of their 19 correct patches. The only incorrect patch passed the monitor but was rejected by the visible-test gate. At the looser pilot cutoff, a failed draft could still look suspicious even after the agent fixed it.

## Slide 13: Limitations (7:10–7:55)

The game models a worst response over fixed defect families. A coding agent that changes its behavior after seeing the policy could behave differently. The seven additional hidden-only failures come from just three templates. The evidence views are also less complementary than in the toy example: the explanation is constant, and the log overlaps with the test summary.

The pair rejected zero of 18 alternative references and zero of 28 pooled references. The one-sided upper bound is 10.1 percent assuming independent submissions, but those submissions reuse ten templates, so this does not establish a population rejection rate below ten percent.

## Slide 14: Conclusion (7:55–8:25)

On this benchmark, minimax chose one pair, tied the best fixed choice, and beat uniform auditing at the frozen cutoff. The dual explains why randomization gave no gain.

For practical review, run visible tests first and use the monitor for failures the tests miss. More independent templates and evidence views with complementary signals would let us test that result more broadly. The code and data are at the link on the slide. Thank you.
