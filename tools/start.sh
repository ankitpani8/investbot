#!/usr/bin/env bash
# One command to set up or resume everything on the laptop:   bash tools/start.sh   (--no-tests skips step 3)
# Updates the code and Claude Code, installs packages into .venv, runs the tests, builds the data,
# rehearses a paper decision, offers a daily Windows task for the paper clerk, starts the agents in tmux.
set -uo pipefail
cd "$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)" || exit 1
step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
die() { printf '\n\033[31mSTOPPED: %s\033[0m\n' "$*"; exit 1; }

step "1/6 Code and Claude Code"
[ -z "$(git status --porcelain --untracked-files=no)" ] || die "you have uncommitted changes here (git status). Commit or stash them, then run this again."
git checkout -q main && git pull -q --ff-only || die "could not update main"
git log -1 --format='main is at %h, %s'
claude update 2>&1 | tail -1 || true

step "2/6 Python packages (in .venv, not in Ubuntu's Python)"
[ -x .venv/bin/python ] || python3 -m venv .venv || die "run: sudo apt install -y python3-venv   then this script again"
.venv/bin/python -m pip install -q --upgrade pip && .venv/bin/python -m pip install -q --only-binary=TA-Lib -r requirements.txt || die "package installation failed"
.venv/bin/python -c "import lightgbm" 2>/dev/null || die "run: sudo apt install -y libgomp1   then this script again"

step "3/6 Tests (about 10 minutes, once per version of the code)"
tested=".venv/tested_$(git rev-parse HEAD:investbot HEAD:tests HEAD:main.py | sha1sum | cut -c1-12)"
if [ -e "$tested" ]; then echo "This version already passed here."
elif [ "${1:-}" = "--no-tests" ]; then echo "Skipped."
else .venv/bin/python -m pytest -q 2>&1 | tail -3; [ "${PIPESTATUS[0]}" = 0 ] || die "tests failed"; touch "$tested"; fi

step "4/6 Data: all NSE companies (first time: about 3 GB, 30 to 45 minutes)"
.venv/bin/python main.py universe || die "the data build failed; run this script again, it resumes"

step "5/6 Paper decision rehearsal (logs nothing)"
.venv/bin/python main.py slow decide --dry-run || die "the rehearsal failed"

step "6/6 Paper clerk and agents"
if command -v powershell.exe >/dev/null; then
  read -r -p "Create a daily Windows task (08:00, or when the laptop next wakes) that runs the paper clerk? [y/N] " a
  if [ "${a,,}" = y ]; then
    powershell.exe -NoProfile -Command "
      \$a = New-ScheduledTaskAction -Execute 'wsl.exe' -Argument '-d $WSL_DISTRO_NAME -- bash $PWD/tools/paper/monthly.sh';
      \$t = New-ScheduledTaskTrigger -Daily -At 8:00am;
      \$s = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries;
      Register-ScheduledTask -TaskName 'InvestBot paper clerk' -Action \$a -Trigger \$t -Settings \$s -Force | Out-Null" \
      && echo "Created. Remove it with: powershell.exe Unregister-ScheduledTask -TaskName 'InvestBot paper clerk'" || echo "Could not create the task; the agents' runner also calls the clerk while it runs."
  fi
fi
command -v tmux >/dev/null || die "run: sudo apt install -y tmux   then this script again"
if tmux has-session -t investbot 2>/dev/null; then echo "The agents' tmux session is already open."
else tmux new-session -d -s investbot "bash tools/agents/run.sh; exec bash"; echo "Agents started."; fi
echo "Watch them: tmux attach -t investbot   (leave with Ctrl-B, then D)    Status: bash tools/agents/status.sh"
