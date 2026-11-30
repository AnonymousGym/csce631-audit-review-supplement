# CSCE 631 final report

Open main.tex in Overleaf. This project uses the official NeurIPS 2026
stylesheet in camera-ready mode with a course-project footer. The TeX files
for tables and the PDF figure are generated from the course project's
offline evidence and are included so the document builds without credentials.

Compile locally with latexmk -pdf -outdir=build main.tex.
See Appendix A for the evidence-generation commands. The normalized
held-out score rows and replay metadata are in supplement/heldout-analysis.json.

Run python supplement/verify_results.py to independently check the held-out
policy means for the starter and ordinary-coding evaluations. Appendix A
links the PDF's evidence ZIP, which also contains everything needed to replay
the systematic mutation review without an account or API requests.
