#!/usr/bin/env bash
# Assembles the files a Hugging Face Space needs into one folder, ready to upload.
# Usage (from the repo root):  bash deploy/huggingface/build_space.sh [output_dir]
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$REPO/build/hf-space}"

rm -rf "$OUT"
mkdir -p "$OUT/Data"

cp "$REPO/deploy/huggingface/README.md" "$REPO/deploy/huggingface/Dockerfile" \
   "$REPO/deploy/huggingface/requirements.txt" "$REPO/deploy/huggingface/.dockerignore" "$OUT/"
cp "$REPO/Data/diabetic_data.csv" "$OUT/Data/"
for dir in app src knowledge; do
  rsync -a --exclude "__pycache__" --exclude ".DS_Store" "$REPO/$dir" "$OUT/"
done

# Never ship secrets.
if find "$OUT" -name ".env" | grep -q .; then
  echo "Refusing to continue: a .env file ended up in $OUT" >&2
  exit 1
fi

echo "Space files are in $OUT:"
(cd "$OUT" && find . -type f | sort)
