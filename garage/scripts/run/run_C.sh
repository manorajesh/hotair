#!/bin/bash
# C flow for the remaining hero windows; each verified, delivered and copied to the remote, scratch removed
cd /Users/user/code/hotair/local/garage/run
for w in hero2 hero3 hero4 hero5; do
  /Users/user/code/hotair/.venv/bin/python /Users/user/code/hotair/tools/bos_flow.py ../jobs/${w}_C.json --jobs 10 \
    --out-root ../flowout --work ../work/${w}_C > ${w}_C.log 2>&1 && rm -rf ../work/${w}_C && \
  (cd /Users/user/code/hotair && .venv/bin/python bos_rig.py deliver-flow local/garage/rig.json $w C local/garage/flowout \
     --remote $REMOTE) >> ${w}_C.log 2>&1
done
