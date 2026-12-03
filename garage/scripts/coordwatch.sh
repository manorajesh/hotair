#!/bin/bash
# exits (-> notification) when the desktop changes STATUS_desktop.md, QUESTIONS_for_mac.md or QUESTIONS_for_user.md
cd /Users/mano/code/hotair-coord
h() { cat coord/STATUS_desktop.md coord/QUESTIONS_for_mac.md coord/QUESTIONS_for_user.md 2>/dev/null | shasum; }
before=$(h)
for i in $(seq 1 200); do
  sleep 180
  git pull -q --no-edit origin coord >/dev/null 2>&1
  now=$(h)
  if [ "$now" != "$before" ]; then echo "coord changed at $(date +%H:%M)"; git log --oneline -3; exit 0; fi
done
