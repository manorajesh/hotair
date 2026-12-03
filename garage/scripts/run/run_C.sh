#!/bin/bash
# C flow for the remaining hero windows; each verified, delivered and copied to Box, scratch removed
cd /Users/mano/code/hotair/local/garage/run
for w in hero2 hero3 hero4 hero5; do
  /Users/mano/code/hotair/.venv/bin/python /Users/mano/code/hotair/tools/bos_flow.py ../jobs/${w}_C.json --jobs 10 \
    --out-root ../flowout --work ../work/${w}_C > ${w}_C.log 2>&1 && rm -rf ../work/${w}_C && \
  (cd /Users/mano/code/hotair && .venv/bin/python bos_rig.py deliver-flow local/garage/rig.json $w C local/garage/flowout \
     --box box:excap-hot-air/hotair_capture_2026-12-02) >> ${w}_C.log 2>&1
done
