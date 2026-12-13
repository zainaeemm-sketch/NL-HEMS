#!/bin/bash
# Runs the commands listed in experiments/queue.txt one after another.
# Lines can be appended while it runs; finished lines are logged in done.txt.
cd "$(dirname "$0")/.."
Q=experiments/queue.txt; D=experiments/done.txt; L=experiments/results/logs
mkdir -p $L; touch $D
while true; do
  next=$(grep -vxF -f $D $Q | grep -v '^\s*$' | head -1)
  if [ -z "$next" ]; then
    if [ -f experiments/STOP_WHEN_EMPTY ]; then break; fi
    sleep 20; continue
  fi
  name=$(echo "$next" | tr ' /.' '___' | cut -c1-80)
  echo "$(date '+%F %T') START $next" >> $L/queue.log
  bash -c "$next" > "$L/$name.log" 2>&1
  echo "$(date '+%F %T') END($?) $next" >> $L/queue.log
  echo "$next" >> $D
done
