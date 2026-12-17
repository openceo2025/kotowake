#!/usr/bin/env bash
# Build the public copy of this repository: the same history with held-out
# evaluation data removed from every commit. The source checkout is untouched.
#
#   bash scripts/build_public_copy.sh <source-repo> <empty-or-old-output-dir>
#
# Push only the output directory to the public remote, never the source
# checkout (its history still holds the withheld files). The rewrite keeps
# authors, dates and messages, so rebuilding after new commits gives the same
# ids for old commits and the push stays a fast-forward.
set -euo pipefail
SRC="$1"; DST="$2"
rm -rf "$DST"
git -c core.autocrlf=false clone -q --no-local "$SRC" "$DST"
cd "$DST"
git config core.autocrlf false
git branch -q main origin/main 2>/dev/null || true
git checkout -q v2-logic-trace-architecture
git remote remove origin
for t in $(git tag); do git tag -d "$t" >/dev/null; done
export FILTER_BRANCH_SQUELCH_WARNING=1
git filter-branch -f --prune-empty --index-filter '
  git rm -r -q --cached --ignore-unmatch -- data examples/blind_v2 examples/blind_v4 examples/evaluation_v2 \
    examples/quarantine "examples/*holdout*" examples/v2_dev_eval.jsonl examples/v2_eval_phaseA.jsonl \
    docs/reports/phaseA-baseline.json scripts/build_phaseA_eval.py "scripts/build_phaseA_supplement*.py"
' -- main v2-logic-trace-architecture >/dev/null
rm -rf .git/refs/original
git reflog expire --expire=now --all
git gc -q --prune=now --aggressive
git rev-list --all --count
