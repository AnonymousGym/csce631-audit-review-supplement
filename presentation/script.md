# Presentation script: Randomized Evidence Auditing for LLM Coding Agents

Target length: about 13.5 minutes (about 1,850 words at about 140 words per minute).
The time after each slide title is the cumulative target. Text in [brackets] is a cue, not speech.

---

## Slide 1: Title (0:00–0:30)

Hi, I'm Yiming Gao. My project is "Randomized Evidence Auditing for LLM Coding Agents." The question is simple to state. When one LLM checks another LLM's code and can only afford to look at part of the evidence, should it randomize which part it looks at? I'll set the problem up as a game, solve it, and then test the solution on coding tasks it wasn't fit on.

## Slide 2: Motivation (0:30–1:30)

LLM coding agents now produce patches faster than people can review them. A common safety proposal is to put a second LLM in the loop as a monitor that can veto a bad patch.

A submission gives the monitor four kinds of evidence, which I'll call views: the proposed code, the interaction log, the summary of the visible tests, and the agent's public explanation. Every monitor call costs money and latency, so in my setting the auditor can afford two views per submission. It also must not reject too much correct work; I cap that at ten percent.

So which two views should it read? A fixed choice is predictable. If everyone knows the explanation is never read, nothing keeps it honest. This is the same situation as security games like ARMOR at LAX: commit publicly to a distribution, but draw the actual inspection privately.

## Slide 3: Research question (1:30–2:30)

Here is the research question. With two monitor calls and a rejection cap, does a minimax mixture over view pairs reduce worst-case incorrect acceptance compared with the best fixed pair and with uniform random pairs, on tasks the policy was not fit on? And does a free, deterministic visible-test gate change the answer?

The toy table shows why randomization could help. Pair 1 misses family B, and pair 2 misses family A. Either fixed pair has worst-case loss one. Mixing them half and half brings the worst case down to one half. But that only works because the two pairs have complementary blind spots. Whether real LLM monitors have that structure is an empirical question, and it's what the experiment measures.

## Slide 4: The game (2:30–3:45)

Here is the game. The defender, the auditor, commits to a distribution p over the six pairs of views. The opponent sees p and picks a defect family j, which is the kind of error the submission contains. Then one pair is drawn privately, two monitors each score one view, and the submission is vetoed if either score crosses the cutoff tau.

The game is zero-sum. On information: the opponent knows the distribution but not the realized pair, and each monitor sees only its own view, never the hidden tests. The payoff L_ij is the fraction of family-j submissions that are incorrect and still accepted by pair i. Separately, r_i is how often pair i rejects correct reference solutions, and the mixture must keep r-transpose-p at most ten percent.

One practical point: I score every view of every submission once. I can then replay any policy exactly on the cached scores, so all policies are compared on identical data.

## Slide 5: Solving it (3:45–5:00)

The defender's problem is a linear program: minimize the worst column of L-transpose-p, subject to the rejection cap and p being a distribution. Its dual is on the left. The dual variable q is the opponent's equilibrium mix over defect families, lambda is the shadow price of the rejection cap, and a policy's exploitability is how far its worst column sits above the minimax value.

The assumptions matter, so here they are. The game is zero-sum. The commitment is credible. The opponent chooses only the family, while the distribution inside each family is fixed. And monitor scores are treated as fixed draws. Under these, the feasible set is convex and compact and the payoff is bilinear. Sion's minimax theorem then says the Stackelberg commitment value equals the simultaneous saddle-point value, so committing first costs the defender nothing.

I want to separate theory from evidence. The LP guarantees optimality only on the training matrix. How the policy does on new tasks, and whether the rejection cap still holds there, are empirical questions, which I measure with uncertainty intervals.

## Slide 6: Experimental setup (5:00–6:00)

The benchmark has 30 Python maintenance templates, split 15 training, 5 validation, and 10 held-out. Each template has a correct reference solution plus up to four single-edit mutations: change an arithmetic operator, change a comparison, bump an integer literal, or negate a condition. That gives 94 controls, labeled by visible and hidden tests. The monitor is Claude Sonnet 4.5, with one call per view, so 376 calls.

The protocol was frozen before any test scores were read. The cutoff is chosen on the validation references only, the LP is fit on training, and then everything is replayed on the held-out set. The baselines are the best fixed pair, uniform pairs, all four views, no monitoring, a zero-call visible-test gate, and the gate followed by the minimax pair. The metric is worst-family incorrect acceptance, with task-level bootstrap intervals. I also ran real LLM coding agents, Claude and Nemotron, plus two repeat scorings.

## Slide 7: How the scope evolved (6:00–6:45)

A word on scope, because it changed. I proposed 300 trajectories in which the coding agent was prompted into four adversarial behaviors, followed by an adaptive phase. The 20-trajectory pilot already returned a pure strategy, and its labels couldn't separate a planted bug from an ordinary mistake. So I switched to the controlled mutation benchmark, where the opponent's action set is known exactly. I want to be clear that the full adversarial study and the adaptive phase were not run.

## Slide 8: Result 1, training fit (6:45–7:45)

Here is the training loss matrix at the selected cutoff. Every pair that contains the code view has the same row: zero everywhere except 12.5 percent on literal mutations. The pairs without code miss almost everything.

Those three code pairs tie, and the solver returns code plus log, with value 12.5 percent. The best fixed pair also gets 12.5 percent, so the gain from mixing is exactly zero. The dual certificate explains why. The opponent's equilibrium is to play the literal family, and every code pair misses one in eight literals, so no mixture can get below one eighth. The cap multiplier is zero because the cap isn't binding. In short, there are no complementary blind spots, so theory predicts no value from randomizing.

## Slide 9: Result 2, held-out (7:45–9:00)

[Point at the blue rows.] This is held-out worst-family loss on ten new templates, with 95 percent bootstrap intervals; the right column is reference rejection.

Minimax and the best fixed pair are the same policy, at 25 percent, and they reject no references. Uniform pairs do much worse, at 58 percent. The paired difference is minus 33 points with an interval from minus 44 to minus 12, and a sign-flip test gives p of about 0.008. That is the comparison this sample clearly supports.

The visible-test gate also gets 25 percent with zero calls. Put it first and then use the pair, and the loss drops to 12.5 percent in the original set. That difference was inconclusive because it rested on just two failures that passed visible tests. In a separate follow-up, I scored 54 additional ordinary mutations chosen before looking at their test outcomes. Seven passed visible tests but failed a hidden check. The same frozen pair caught all seven.

## Slide 10: Why the code view dominates (9:00–10:15)

These analyses were done after the results were frozen, so they're exploratory. On the left is how well each view separates correct from incorrect controls. Code is perfect, with an AUROC of 1.0. Tests and log are around 0.82. The explanation is 0.42, below chance, which makes sense because in this benchmark it's the same sentence for every control. Also, failing tests only got a mean score of 0.41, so the monitor prompt, which asks about suspicion, under-weights an openly failing test.

On the right is what set the cutoff of 0.85. It was a single score: one validation reference got 0.80 on that constant explanation. With five references, one alarm is twenty percent, and the rule requires every pair to pass, so the least informative view set the cutoff for all of them. In short, the benchmark gives randomization little chance: one view is nearly perfect and the others are weak or redundant.

## Slide 11: Cutoff sweep (10:15–11:00)

So I refit the whole game at every feasible cutoff. Two findings hold throughout. First, the gain from mixing is zero at every cutoff. When the solver returns a mixture, it's a tie between code pairs. So the null result doesn't depend on the cutoff. Second, the cutoff is a real trade-off. Between 0.4 and 0.75 the pair catches every held-out failure but rejects ten to fifteen percent of the references in expectation. At 0.85 it rejects none but misses a quarter of the worst family.

## Slide 12: Robustness and real agents (11:00–12:00)

Two robustness checks. I rescored all 35 held-out controls twice. The pair's veto changed on 4 of 35, so monitor noise is real, but no reference veto changed. Of a thousand development resamples, 942 produced valid refits. The minimax value equaled the best fixed value in every valid refit.

With real LLM coding agents, Claude got 9 of 10 tasks right and Nemotron got 10 of 10. The fitted pair rejected none of the 19 correct patches. The only incorrect patch slipped past the monitor and was caught by the test gate. At the looser pilot cutoff, the log view flagged drafts that had already been repaired, so a legitimate revision can look suspicious.

## Slide 13: Limitations (12:00–12:45)

The game represents a worst response over fixed defect families. It doesn't measure how a model changes behavior after seeing the policy. The original two and the seven additional hidden-only failures are still small groups. The pair rejected none of the eighteen alternative references and none of the twenty-eight pooled references. The one-sided upper bound is 10.1 percent even if we treat submissions as independent, and they reuse the same ten templates.

## Slide 14: Conclusion (12:45–13:30)

On this benchmark, randomizing the two evidence views gave no gain. Minimax chose one pair, tied the best fixed pair, and beat uniform auditing by 33 points at the frozen cutoff.

The dual certificate explains the tie. For practical review, run visible tests first and use a monitor for the failures those tests miss. The additional controls show that the monitor can catch some of those failures, but there are only three templates in that subgroup. The next step is to add independent templates and evaluate evidence views that provide complementary signals. The code and data are at the link on this slide. Thank you.
