# CSCE 631 defensive audit study

This is the defensive reproduction package for the [course report](latex/report.pdf).
Version [v1.2.3](https://github.com/AnonymousGym/csce631-audit-review-supplement/tree/v1.2.3)
contains the [interactive deck](Randomized_Evidence_Auditing_Slides.html),
its [PDF export](Randomized_Evidence_Auditing_Slides.pdf), the
[Beamer slide PDF](presentation/slides.pdf), and the [embedded evidence archive](latex/supplement/evidence.zip), and all offline
inputs for the reported defensive benchmark. The [protocol](PROTOCOL.md)
summarizes primary and follow-up collection.

Use Python 3.11.3. From the repository root:

```sh
python -m pip install -r requirements-lock.txt
sh scripts/reproduce_release.sh
```

The verification script checks the shipped JSON, regenerates the original
94 and all additional mutation monitor payloads, runs the portable tests,
and regenerates the report's tables, figures, and evidence ZIP. It does
not make model requests. The final command forces no PDF build; to render
the report with TeX Live, run:

```sh
cd latex
latexmk -pdf -outdir=build main.tex
```

The public slides show a video-link placeholder. The course submission copy links to the recording.
To link a recording in a local copy, run presentation/set_video_link.sh with the URL as its argument.

The flat ZIP has the equivalent per-result commands in its
[README.txt](README.txt). File fingerprints and preregistration commits are
in the normalized follow-up data.
