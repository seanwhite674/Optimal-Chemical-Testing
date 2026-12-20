#!/bin/bash
# Sync code with GitHub and the Thesis/ folder with Overleaf
set -e
msg="${1:-Sync}"
git add -A
git commit -m "$msg" || true
git pull
git subtree pull --prefix=Thesis overleaf main --squash -m "Pull thesis from Overleaf"
git push
git subtree push --prefix=Thesis overleaf main
