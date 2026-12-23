#!/usr/bin/env bash
set -euo pipefail

export PATH="/Library/TeX/texbin:$PATH"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR/report"

pdflatex -interaction=nonstopmode report.tex
bibtex report || true
pdflatex -interaction=nonstopmode report.tex
pdflatex -interaction=nonstopmode report.tex

mv report.pdf "$ROOT_DIR/report.pdf"
rm -f report.aux report.bbl report.blg report.log report.out report.synctex.gz
