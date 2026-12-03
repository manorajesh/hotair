#!/bin/bash
cd /Users/user/code/hotair/local/garage/run
deliver() { rm -rf ../work/$1_C && (cd /Users/user/code/hotair && .venv/bin/python bos_rig.py deliver-flow local/garage/rig.json $1 C \
            local/garage/flowout --remote $REMOTE) >> $1_C.log 2>&1; }
until grep -q "done in\|Traceback" hero2_C.log; do sleep 10; done
grep -q "done in" hero2_C.log && deliver hero2
for w in hero3 hero4 hero5; do
  /Users/user/code/hotair/.venv/bin/python /Users/user/code/hotair/tools/bos_flow.py ../jobs/${w}_C.json --jobs 10 \
    --out-root ../flowout --work ../work/${w}_C > ${w}_C.log 2>&1 && deliver $w
done
echo ALLDONE >> hero5_C.log
