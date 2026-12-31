#!/bin/sh
# Official training run: starts from random weights, stops itself, freezes bot.json.
# Run from the entry root (the folder that contains src/ and competitors/).
cd "$(dirname "$0")/../.." || exit 1
exec caffeinate -is node --import tsx competitors/claude-fable-5.2/train.ts --tag official --minutes 86 --hard 89.5 --workers 10
