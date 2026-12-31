#!/bin/zsh
# Official training run: starts from random weights, stops itself within 90 minutes (training + selection), 10 workers.
# Run from anywhere; everything is written inside competitors/claude-opus-5.5/runs/official.
set -e
HERE=${0:A:h}
ROOT=$HERE/../..
cd $ROOT
mkdir -p $HERE/runs
echo "launch $(date)" > $HERE/runs/official.out
pmset -g batt >> $HERE/runs/official.out
uptime >> $HERE/runs/official.out
exec caffeinate -is npx tsx competitors/claude-opus-5.5/train.ts --minutes 89 --select 4 --workers 10 --seed 1 --rand 0.25 --lineages 3 --cull 20,40 --out runs/official >> $HERE/runs/official.out 2>&1
