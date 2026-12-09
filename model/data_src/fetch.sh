#!/usr/bin/env bash
# Download DRUNKTEXT and its source corpora (Shetty, Joshi & Kanhere, INLG 2026; Apache-2.0)
set -euo pipefail
cd "$(dirname "$0")" && mkdir -p raw && cd raw
BASE=https://github.com/unswnlp/drunk-llm-vulnerabilities/raw/main/dataset
for f in heldout-drunk-texts-data.txt train-drunk-texts-data.txt tfln.zip reddit.zip; do
  curl -fL -o "$f" "$BASE/$f"
done
unzip -qo tfln.zip -x '__MACOSX/*'
unzip -qo reddit.zip -x '__MACOSX/*'
