CSCE 631 course evidence archive
1. Install dependencies from requirements.txt using Python 3.11.
2. Run python analyze_mutation_review.py --normalized mutation-normalized.json --output rebuilt.json
3. Compare rebuilt.json with mutation-analysis.json.
4. Run python verify_results.py to verify both earlier held-out runs.
5. Run python refit_mutation_review.py --normalized mutation-normalized.json --output rebuilt-refit.json
6. Run python compare_ordinary_agents.py --claude ordinary-submissions.json --nemotron nemotron-submissions.json --mutation mutation-analysis.json --output rebuilt-agents.json
7. Run python analyze_sample_size.py --normalized mutation-normalized.json --mutation mutation-analysis.json --claude ordinary-submissions.json --nemotron nemotron-submissions.json --output rebuilt-sample-size.json
8. Run python analyze_heldout_rescores.py --normalized heldout-rescores.json --output rebuilt-rescores.json
9. Run PYTHONPATH=src python scripts/regenerate_mutation_controls.py to verify the original catalog controls and monitor evidence payloads.
10. Run python analyze_cutoff_sensitivity.py --normalized mutation-normalized.json --output rebuilt-cutoff.json (post-hoc cutoff sweep; compare with cutoff-sensitivity.json).
11. Run python analyze_final_followups.py --normalized final-followups-normalized.json --output rebuilt-followups.json (compare with final-followups-analysis.json).
12. Run PYTHONPATH=src python scripts/regenerate_followup_controls.py to verify the new mutation payloads against their committed manifest fingerprint.
The defensive source, tests, configs and derived data are at https://github.com/AnonymousGym/csce631-audit-review-supplement/tree/v1.2.2
All commands work offline after dependency installation. The collection manifest contains the exact monitor evidence payloads. The score rows identify the frozen corpus.
