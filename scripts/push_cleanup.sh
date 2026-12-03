#!/usr/bin/env bash
# Push the validated solution and remove the obsolete research branch.
#
# Run this from anywhere after authenticating to GitHub (HTTPS token or SSH):
#   bash scripts/push_cleanup.sh
#
# GitHub no longer accepts account passwords for HTTPS pushes; use a
# Personal Access Token when prompted for the password.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> pushing solution/qic-2026"
git push -u origin solution/qic-2026

echo "==> pushing cleaned main (removes stale log_list.* files)"
git push origin main

echo "==> deleting obsolete flawed branch kilo/proud-laser-x9a"
git push origin --delete kilo/proud-laser-x9a || \
    echo "    (branch already deleted, or the token lacks delete permission)"

echo "==> done"
git log --oneline --decorate -4 --all
