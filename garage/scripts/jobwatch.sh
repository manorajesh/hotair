#!/bin/bash
# exits when a new delivery to the remote completes or a job fails
cd /Users/user/code/hotair/local/garage/run
n0=$(cat hero*_?.log 2>/dev/null | grep -c "copied to box")
for i in $(seq 1 400); do
  sleep 15
  if grep -l "Traceback\|Error" hero*_?.log 2>/dev/null | head -1 | grep -q .; then echo "FAILURE: $(grep -l 'Traceback\|Error' hero*_?.log)"; exit 0; fi
  n=$(cat hero*_?.log 2>/dev/null | grep -c "copied to box")
  if [ "$n" -gt "$n0" ]; then echo "delivered: $(grep -l 'copied to box' hero*_?.log | tr '\n' ' ') at $(date +%H:%M)"; exit 0; fi
done
