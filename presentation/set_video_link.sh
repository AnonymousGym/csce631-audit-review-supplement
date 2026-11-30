#!/bin/sh
# Build in scratch space, then apply the validated link and both PDF outputs.
set -eu
if [ "$#" -ne 1 ]; then
    printf '%s\n' "Usage: $0 <video-URL>" >&2
    exit 2
fi
project_dir=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
export PATH="/Library/TeX/texbin:$PATH"
"${PYTHON:-$HOME/anaconda3/bin/python}" - "$project_dir" "$1" <<'PY'
import html
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import urlsplit

root, url = Path(sys.argv[1]), sys.argv[2]
parsed = urlsplit(url)
if (parsed.scheme not in {"https", "http"} or not parsed.hostname or parsed.username is not None
        or any(c.isspace() or c in '<>{}\\\"^' for c in url)):
    raise SystemExit("Provide a complete HTTP(S) video URL with special characters percent-encoded.")

deck_dir = root / "presentation"
tex_file = deck_dir / "slides.tex"
html_file = root / "Randomized_Evidence_Auditing_Slides.html"
tex = tex_file.read_text()
link_definition = re.compile(
    r"^\\(?:newcommand\{\\videolink\}\{\\url\{([^{}\n]+)\}\}|urldef\{\\videolink\}\\url\{([^{}\n]+)\})$",
    re.MULTILINE,
)
matches = list(link_definition.finditer(tex))
if len(matches) != 1:
    raise SystemExit("Expected one video-link definition in slides.tex.")
old = matches[0].group(1) or matches[0].group(2)
old_html, new_html = html.escape(old), html.escape(url)
anchor = f'href="{old_html}">{old_html}</a>'
html_decks = [html_file]
mirror = deck_dir / "slides.html"
if mirror.is_file():
    html_decks.append(mirror)
web_edits = {}
for path in html_decks:
    web = path.read_text()
    if web.count(anchor) != 1:
        raise SystemExit(f"The HTML video link in {path.name} and Beamer video link do not match.")
    web_edits[path] = web.replace(anchor, f'href="{new_html}">{new_html}</a>', 1)
tex = link_definition.sub(lambda _: r"\urldef{\videolink}\url{" + url + "}", tex)

def replace(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = (path.stat().st_mode & 0o777) if path.exists() else 0o644
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
        temp.write(data)
    try:
        pending.chmod(mode)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)

with TemporaryDirectory(prefix="csce631-video-link-") as temp:
    scratch = Path(temp)
    (scratch / "slides.tex").write_text(tex)
    shutil.copytree(deck_dir / "figures", scratch / "figures")
    log = subprocess.run(
        ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "slides.tex"],
        cwd=scratch, capture_output=True, text=True,
    )
    if log.returncode:
        sys.stderr.write(log.stdout + log.stderr)
        raise SystemExit("Slide build failed. The original files were not changed.")
    pdf = (scratch / "slides.pdf").read_bytes()
    replace(tex_file, tex.encode())
    for path, web in web_edits.items():
        replace(path, web.encode())
    replace(deck_dir / "slides.pdf", pdf)
    replace(root / "submission" / "Presentation_Slides_Yiming_Gao.pdf", pdf)
print("Updated the Beamer and HTML video links and rebuilt the presentation PDF.")
PY
