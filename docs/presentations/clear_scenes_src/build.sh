#!/bin/bash
# Build docs/presentations/geocarb_clear_scenes.pptx from deck.md.
# Needs pandoc (conda env "docs") and the analysis env Python. custom-ref.pptx is the pandoc reference deck
# (made from pandoc's default with make_ref.py: Cambria/Calibri, wide-figure and figure+text layouts).
# postprocess.py sets picture alt text and adds plain-text fallbacks for the native equations
# (PowerPoint shows the native equations; other viewers show the fallback).
set -e
SRC=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$SRC/../../.." && pwd)
PY=${PY:-/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python}
PANDOC=${PANDOC:-$HOME/miniforge3/envs/docs/bin/pandoc}
OUT=${1:-$REPO/docs/presentations/geocarb_clear_scenes.pptx}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
sed -e "s#](P/#]($REPO/plots/clouds/#g" -e "s/QF = 0/QF\xc2\xa0=\xc2\xa00/g" "$SRC/deck.md" > "$TMP/build.md"
"$PANDOC" "$TMP/build.md" -o "$TMP/raw.pptx" --reference-doc="$SRC/custom-ref.pptx"
"$PY" "$SRC/postprocess.py" "$TMP/raw.pptx" "$OUT"
echo "$OUT"
