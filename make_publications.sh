#!/usr/bin/env bash
# Build every venue version of the paper from the master source in paper/.
#   publications/arxiv/       named version for arXiv (pdfLaTeX source zip + PDF)
#   publications/flores2027/  anonymous version for FLoRes 2027 review (PDF for OpenReview)
# Usage: ./make_publications.sh
set -euo pipefail
cd "$(dirname "$0")"
TECTONIC="${TECTONIC:-$HOME/.local/bin/tectonic}"
PY="${PY:-.venv/bin/python}"

# master builds (XeTeX)
(cd paper && "$TECTONIC" -X compile main.tex >/dev/null && "$TECTONIC" -X compile paper_named.tex >/dev/null)

# arXiv: named, pdfLaTeX-compatible source with Urdu snippets as images
A=publications/arxiv
rm -rf "$A/source" "$A/arxiv_upload.zip" "$A/paper.pdf"
"$PY" -I src/make_arxiv.py paper "$A/source"
mv "$A/source/main.pdf" "$A/paper.pdf"
(cd "$A/source" && zip -qr ../arxiv_upload.zip main.tex main.bbl acl.sty acl_natbib.bst references.bib tables urdu)

# FLoRes 2027: anonymous review version (ACL template, review mode with line numbers)
F=publications/flores2027
mkdir -p "$F"
cp paper/main.pdf "$F/paper_anonymous.pdf"

# copy of the named paper at the repository root
cp paper/paper_named.pdf paper.pdf

echo "built:"; ls -l "$A/paper.pdf" "$A/arxiv_upload.zip" "$F/paper_anonymous.pdf" paper.pdf
