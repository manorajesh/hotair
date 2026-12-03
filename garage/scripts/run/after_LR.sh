#!/bin/bash
cd /Users/mano/code/hotair/local/garage/run
until grep -q ALLDONE hero4_L.log 2>/dev/null; do sleep 20; done
WINS="hero5 hero4" ./previews_all.sh
cd /Users/mano/code/hotair && .venv/bin/python -c "
import sys, json; sys.path.insert(0,'.'); import bos_rig as B
cfg=json.load(open('local/garage/rig.json')); _,o=B.pkg_dirs(cfg); fs=B.write_manifest(o); print(len(fs), 'files in the final manifest')" >> local/garage/run/previews.log 2>&1
rclone copyto local/garage/outbox/hotair_capture_2026-12-02/manifest.json box:excap-hot-air/hotair_capture_2026-12-02/manifest.json
echo "ALL PREVIEWS DONE $(date +%H:%M)" >> local/garage/run/previews.log
