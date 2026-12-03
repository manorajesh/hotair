#!/bin/bash
# read-only pulls of the desktop's v3 models (bos_field.pt) and hulls (gzip on the fly, nothing written there)
cd /Users/user/code/hotair/local/garage/3d
for h in 1 2 3 4 5; do
  mkdir -p hero$h
  scp -q user@desktop:/home/user/hotair_work/runs/v3/hero$h/full/s2/bos_field.pt hero$h/ < /dev/null
  scp -q user@desktop:/home/user/hotair_work/runs/v3/hero$h/full/s2/dT_volume.json hero$h/ < /dev/null
  ssh user@desktop "gzip -1 -c /home/user/hotair_work/runs/v3/hero$h/full/s2/hull.pt" < /dev/null > hero$h/hull.pt.gz.part && mv hero$h/hull.pt.gz.part hero$h/hull.pt.gz
  echo "hero$h done $(date +%H:%M:%S) $(ls -la hero$h | tr '\n' ' ')" >> pull.log
done
echo ALLDONE >> pull.log
