#!/usr/bin/env bash
# The paper clerk. Safe to run as often as you like: it does nothing unless something is due.
#   - days 1 to 10 of a month: refresh the data, log the month's decision once, write the report
#   - after that decision: one Claude review of the month before it (docs/paper/reviews)
#   - otherwise: refresh the report when it is a week old
#   - every day: save NSE's bulk and block deals; days 1 to 10: the same rule in 13 other countries (docs/WORLD.md)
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

publish() {  # commit docs/paper and push it; the decision must never wait for the review
  git add docs/paper
  git diff --cached --quiet && return 0
  git commit -q -m "$1"
  for _ in 1 2 3; do
    git push -q origin HEAD:main && { say "Pushed to GitHub: $1"; return 0; }
    git fetch -q origin && git rebase -q origin/main || { git rebase --abort 2>/dev/null; break; }
  done
  say "FAILED: could not push. It is only on this machine: $WT/docs/paper"; return 1
}

# Claude gets the facts as text and no tools, so it can only answer with text. `slow review --answer` decides what is saved.
review() {
  "$PY" main.py slow review --due >/dev/null 2>>"$LOG" || { [ $? = 3 ] && return 0; say "FAILED: could not check for a review (see $LOG)"; return 1; }
  local today="$HOME_DIR/review_tried_$(date +%F)" t reason=""
  [ -e "$today" ] && [ "${1:-}" != "--force" ] && return 0  # one try a day
  command -v claude >/dev/null || PATH="$PATH:$HOME/.local/bin:$HOME/.claude/local:$(ls -d "$HOME"/.nvm/versions/node/*/bin 2>/dev/null | tail -1)"
  command -v claude >/dev/null || { say "review skipped: Claude Code not found"; return 0; }
  rm -f "$HOME_DIR"/review_tried_*; touch "$today"
  t="$(mktemp -d)"
  "$PY" main.py slow review --packet "$t/packet.json" 2>>"$LOG" || { say "review failed: no facts (see $LOG)"; return 1; }
  for _ in 1 2; do
    { cat tools/paper/review_prompt.md "$t/packet.json"; [ -z "$reason" ] || printf '\nYour last answer was refused: %s. Answer again in full.\n' "$reason"; } > "$t/ask.txt"
    (cd "$t" && timeout 15m claude -p --model "${REVIEW_MODEL:-opus}" --effort high --tools "" --strict-mcp-config --setting-sources "" \
      --no-session-persistence --output-format text < ask.txt > answer.txt 2>>"$LOG") || { say "review failed: Claude did not answer (usage limit or login?); next try tomorrow"; return 1; }
    if reason=$("$PY" main.py slow review --packet "$t/packet.json" --answer "$t/answer.txt" 2>&1); then
      say "$reason"; rm -rf "$t"; publish "Paper review $(date +%F)"; return
    fi
    reason=$(printf '%s' "$reason" | tail -1); say "review refused: $reason"
  done
  say "review failed twice; the answer is in $t"; return 1
}

# Other countries: one try a day until every market is logged. Trouble here never touches India's log.
world() {
  local today="$HOME_DIR/world_tried_$(date +%F)" out rc
  [ -e "$today" ] && [ "${1:-}" != "--force" ] && return 0
  rm -f "$HOME_DIR"/world_tried_*; touch "$today"
  out=$("$PY" main.py world run 2>>"$LOG"); rc=$?
  [ $rc = 3 ] && return 0
  say "${out:-world run failed (see $LOG)}"
  publish "World paper log $(date +%F)"
}

say "Deals: $("$PY" main.py slow deals 2>>"$LOG" || echo "failed (see $LOG)")"

if [ "${1:-}" != "--force" ]; then
  "$PY" main.py slow due 2>>"$LOG"; due=$?
  [ $due = 3 ] && { world || true; review; exit $?; }
  [ $due = 0 ] || { say "FAILED: could not check what is due (see $LOG)"; exit 1; }
fi

say "Refreshing the panel"
"$PY" main.py universe >>"$LOG" 2>&1 || { say "FAILED: the data refresh (see $LOG). Nothing was logged."; exit 1; }
if out=$("$PY" main.py slow decide 2>&1); then say "$out"; rc=0; else say "NOT LOGGED: $out"; rc=1; fi
"$PY" main.py slow paper >>"$LOG" 2>&1 || { say "report failed"; rc=1; }
publish "Paper log $(date +%F)" || exit 1
world "${1:-}" || true
review "${1:-}" || true
exit $rc
