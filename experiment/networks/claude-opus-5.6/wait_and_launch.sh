#!/bin/sh
# Waits for AC power + an idle machine (>=85% idle, three checks in a row, 10 s apart), then launches the single official run.
cd "$(dirname "$0")" || exit 1; ok=0
while [ $ok -lt 3 ]; do
  idle=$(top -l 2 -n 0 -s 3 | awk '/CPU usage/{v=$7} END{print int(v)}')
  if pmset -g batt | grep -q "AC Power" && [ "$idle" -ge 85 ]; then ok=$((ok+1)); else ok=0; fi
  echo "$(date '+%H:%M:%S') idle=$idle ok=$ok" >> runs/idle.log; sleep 7
done
exec ./run_official.sh
