#!/usr/bin/env bash
# Deploy static HTML pages (Calculator, Survey, Diagrams, Reports) to orphan `gh-pages` branch.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# Ensure calculator index.html is freshly built
python3 minimax-h3/calculator/build_calculator.py

TMP_DIR="$(mktemp -d /tmp/vchrono-gh-pages.XXXXXX)"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT

mkdir -p "$TMP_DIR/assets" \
         "$TMP_DIR/minimax-h3/calculator" \
         "$TMP_DIR/minimax-h3/survey" \
         "$TMP_DIR/minimax-h3/diagrams/previews" \
         "$TMP_DIR/minimax-h3/reports"

touch "$TMP_DIR/.nojekyll"
cp assets/icon.svg "$TMP_DIR/assets/"
# Root index.html serves the MiniMax H3 Serving Calculator directly
cp minimax-h3/calculator/index.html "$TMP_DIR/index.html"
cp minimax-h3/calculator/index.html "$TMP_DIR/minimax-h3/calculator/index.html"
cp minimax-h3/survey/index.html "$TMP_DIR/minimax-h3/survey/index.html"
cp minimax-h3/diagrams/*.html "$TMP_DIR/minimax-h3/diagrams/"
cp minimax-h3/diagrams/previews/*.png "$TMP_DIR/minimax-h3/diagrams/previews/"
cp minimax-h3/reports/*.html "$TMP_DIR/minimax-h3/reports/"

# Strict sanitization guard before publishing to Pages
if rg -n -i '(woa\.com|juliandeng|apdcephfs|taijifs|28\.\d+\.\d+\.\d+|/Users/|/home/yangshen)' "$TMP_DIR"; then
  echo "ERROR: Sensitive string detected in Pages bundle! Aborting deploy." >&2
  exit 1
fi

MAIN_SHA="$(git rev-parse --short HEAD)"
REMOTE_URL="$(git remote get-url origin)"

# Build orphan gh-pages commit and force-push cleanly using repo's configured credential helper
git -C "$TMP_DIR" init -b gh-pages
git -C "$TMP_DIR" config user.name "$(git config user.name)"
git -C "$TMP_DIR" config user.email "$(git config user.email)"
git -C "$TMP_DIR" config credential.helper ""
git -C "$TMP_DIR" config credential.https://github.com.username "$(git config credential.https://github.com.username)"
git -C "$TMP_DIR" config credential.https://github.com.helper ""
git -C "$TMP_DIR" config --add credential.https://github.com.helper "$(git config --get-all credential.https://github.com.helper | tail -n 1)"
git -C "$TMP_DIR" add -A
git -C "$TMP_DIR" commit -m "deploy(pages): publish calculator, survey, and diagrams from main@${MAIN_SHA}"
git -C "$TMP_DIR" remote add origin "$REMOTE_URL"
git -C "$TMP_DIR" push --force origin gh-pages

echo "Pushed gh-pages from main@${MAIN_SHA} to ${REMOTE_URL}"
