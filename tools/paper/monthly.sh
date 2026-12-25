#!/usr/bin/env bash
# The paper clerk. Safe to run as often as you like: it does nothing unless something is due.
#   - days 1 to 10 of a month: refresh the data, log the month's decision once, write the report
#   - otherwise: refresh the report when it is a week old
# Works in its own git worktree, so it never touches files you are editing. Places no orders.
set -uo pipefail
REPO="$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)"
HOME_DIR="${INVESTBOT_AGENTS_HOME:-$HOME/investbot_agents}"
WT="$HOME_DIR/worktrees/_paper"; LOG="$HOME_DIR/logs/paper.log"; PY="$REPO/.venv/bin/python"
mkdir -p "$HOME_DIR/logs" "$HOME_DIR/worktrees" "$HOME_DIR/locks"
exec 9>"$HOME_DIR/locks/paper.lock"; flock -n 9 || exit 0
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

git -C "$REPO" fetch -q origin || { say "GitHub not reachable; will try again next time"; exit 1; }
if [ -d "$WT" ]; then git -C "$WT" checkout -q --force --detach origin/main
else git -C "$REPO" worktree prune; git -C "$REPO" worktree add -q --detach "$WT" origin/main; fi || { say "worktree failed"; exit 1; }
cd "$WT" || exit 1
[ "${1:-}" = "--force" ] || "$PY" main.py slow due || exit 0

say "Refreshing the panel"
"$PY" main.py universe >>"$LOG" 2>&1 || { say "FAILED: the data refresh (see $LOG). Nothing was logged."; exit 1; }
if out=$("$PY" main.py slow decide 2>&1); then say "$out"; rc=0; else say "NOT LOGGED: $out"; rc=1; fi
"$PY" main.py slow paper >>"$LOG" 2>&1 || { say "report failed"; rc=1; }
git add docs/paper
if ! git diff --cached --quiet; then
  git commit -q -m "Paper log $(date +%F)"
  for i in 1 2 3; do
    git push -q origin HEAD:main && { say "Pushed to GitHub"; exit $rc; }
    git fetch -q origin && git rebase -q origin/main || { git rebase --abort 2>/dev/null; break; }
  done
  say "FAILED: could not push. The decision is only on this machine: $WT/docs/paper"; exit 1
fi
exit $rc
