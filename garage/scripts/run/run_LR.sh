#!/bin/bash
# after the C runs: hero4 and hero5 L+R on the Mac (taken over from the desktop, see coord 08:40)
cd /Users/mano/code/hotair/local/garage/run
until grep -q ALLDONE hero5_C.log 2>/dev/null; do sleep 20; done
deliver() { rm -rf ../work/$1_$2 && (cd /Users/mano/code/hotair && .venv/bin/python bos_rig.py deliver-flow local/garage/rig.json $1 $2 \
            local/garage/flowout --box box:excap-hot-air/hotair_capture_2026-12-02) >> $1_$2.log 2>&1; }
for j in hero5_R hero5_L hero4_R hero4_L; do
  w=${j%_*}; c=${j#*_}
  [ -e STOP_$j ] && continue
  /Users/mano/code/hotair/.venv/bin/python /Users/mano/code/hotair/tools/bos_flow.py ../jobs/${j}.json --jobs 5 \
    --out-root ../flowout --work ../work/${j} > ${j}.log 2>&1 && deliver $w $c
done
echo ALLDONE >> hero4_L.log
