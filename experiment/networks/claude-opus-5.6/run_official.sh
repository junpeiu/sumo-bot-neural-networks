#!/bin/sh
# The one official run. Refuses to start unless on AC power. Stops itself (hard watchdog at 90 min).
cd "$(dirname "$0")" || exit 1
pmset -g batt | grep -q "AC Power" || { echo "not on AC power"; exit 1; }
[ -e runs/official/bot.json ] && { echo "official run already done"; exit 1; }
mkdir -p runs/official
{ date; pmset -g batt | head -2; uptime; ps -Ao pcpu,comm -r | head -6; shasum -a 256 *.ts ../../src/*.ts; } > runs/official/machine.txt
caffeinate -is node train.ts --minutes 89 --select 6 --workers 10 --hidden 192,128 --chidden 128,128 --chunks 64 --mb 8192 --epochs 3 --ent 0.008 --gamma0 0.985 --gamma1 0.995 --draw 0.9 --draw1 0.3 --stallSteps 200 --boot 0.06 --shapeEnd 0.08 --out runs/official > runs/official/stdout.txt 2> runs/official/stderr.txt &
P=$!; ( sleep 5390; pkill -P $P; kill $P ) 2>/dev/null & W=$!
wait $P; pkill -P $W; kill $W 2>/dev/null; date >> runs/official/machine.txt
