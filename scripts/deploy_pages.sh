#!/usr/bin/env bash
# Deploy static HTML pages (Calculator, Survey, Diagrams, Reports) to the `gh-pages` branch.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

case "${1:-all}" in
  all) python3 minimax-h3/calculator/build_calculator.py ;;
  magi2) ;;
  *) echo "Usage: $0 [all|magi2]" >&2; exit 2 ;;
esac
python3 magi2/build_report.py
git diff --exit-code HEAD -- magi2/index.html >/dev/null || {
  echo "Commit the rebuilt MAGI-2 report before publishing." >&2
  exit 1
}

TMP_DIR="$(mktemp -d /tmp/vchrono-gh-pages.XXXXXX)"
cleanup() { rm -rf "$TMP_DIR"; rm -f "$TMP_DIR.index"; }
trap cleanup EXIT

if [[ "${1:-all}" = all ]]; then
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
fi

# Deploy only committed report assets, never run logs or environment files.
git archive HEAD magi2/index.html magi2/compare_videos magi2/results magi2/profiles magi2/parallel_offload.json \
    magi2/summary_measured.json magi2/revisions.json magi2/log_observations.json \
    magi2/scripts/vivid_prompt.txt | tar -x -C "$TMP_DIR"

# Strict sanitization guard before publishing to Pages
command -v rg >/dev/null
if rg -n -i '(woa\.com|juliandeng|apdcephfs|taijifs|28\.\d+\.\d+\.\d+|/Users/|/home/yangshen)' "$TMP_DIR"; then
  echo "ERROR: Sensitive string detected in Pages bundle! Aborting deploy." >&2
  exit 1
else
  scan_rc=$?
  [[ "$scan_rc" -eq 1 ]] || exit "$scan_rc"
fi

MAIN_SHA="$(git rev-parse --short HEAD)"
# Preserve existing Pages history and unrelated content, even for a partial deploy.
git fetch origin refs/heads/gh-pages
BASE="$(git rev-parse FETCH_HEAD)"
export GIT_INDEX_FILE="$TMP_DIR.index"
git read-tree "$BASE"
git --work-tree="$TMP_DIR" add --ignore-removal -f -- .
TREE="$(git write-tree)"
if [[ "${1:-all}" = magi2 ]]; then
  git diff --cached --quiet "$BASE" -- . ':(exclude)magi2' || {
    echo "Unexpected changes outside magi2" >&2
    exit 1
  }
fi
git diff --cached --stat "$BASE"
if git diff --cached --quiet "$BASE"; then
  echo "Pages already up to date."
  exit 0
fi
COMMIT="$(git commit-tree "$TREE" -p "$BASE" -m "deploy(pages): publish ${1:-all} from main@$MAIN_SHA")"
git push origin "$COMMIT:refs/heads/gh-pages"
echo "Pushed gh-pages $COMMIT from main@$MAIN_SHA"
