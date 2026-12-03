#!/bin/bash
cd /Users/mano/code/hotair
for w in hero1 hero2 hero3; do
  nice -n 10 .venv/bin/python tools/flow_preview.py local/garage/build/hotair_capture_2026-12-02 $w --cams C \
     --raw-dir /Users/mano/Downloads/clips-hot-air-v2 >> local/garage/run/previews.log 2>&1 || { echo "FAILED $w" >> local/garage/run/previews.log; continue; }
  .venv/bin/python -c "
import sys, json, os; sys.path.insert(0,'.'); import bos_rig as B
cfg=json.load(open('local/garage/rig.json')); build,_=B.pkg_dirs(cfg); d='previews/$w'
B.deliver(cfg, [d+'/'+f for f in os.listdir(build+'/'+d) if not f.startswith('.')])" >> local/garage/run/previews.log 2>&1
  rclone copy local/garage/outbox/hotair_capture_2026-12-02/previews/$w box:excap-hot-air/hotair_capture_2026-12-02/previews/$w >> local/garage/run/previews.log 2>&1
  rclone copyto local/garage/outbox/hotair_capture_2026-12-02/manifest.json box:excap-hot-air/hotair_capture_2026-12-02/manifest.json
  echo "previews $w delivered $(date +%H:%M)" >> local/garage/run/previews.log
done
