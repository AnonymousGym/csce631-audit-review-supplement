# Defensive experiment protocol

The primary frozen catalog has 30 templates split 15/5/10. The study used
standard single-edit controls and correct references. Each patch received
four separate monitor judgments. The cutoff of 0.85 and code-and-log pair
were selected on development data and kept fixed in the follow-ups.

The additional held-out mutation controls were chosen syntactically before
viewing test outcomes. Every selected control was scored. The analysis
reports visible failures and hidden-only failures separately.

The alternative reference collection keeps correct, AST-distinct outputs
from ordinary coding attempts. References are clustered by test template.
The report documents collection provenance and numerical denominators.

This release provides verified offline reproduction. It ships the bounded
evaluator, task catalog, defensive control generators, derived evidence,
and score replay, with no gateway credentials or raw provider responses.
