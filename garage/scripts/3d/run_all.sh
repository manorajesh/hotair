#!/bin/bash
cd /Users/mano/code/hotair
for h in 1 2 3 4 5; do
  until [ -f local/garage/3d/hero$h/hull.pt.gz ]; do sleep 5; done
  .venv/bin/python local/garage/3d/export_web.py hero$h 8 2>&1 | grep -v Warn
  [ -f local/garage/3d/hero$h/sil.npy ] || .venv/bin/python local/garage/3d/silhouette.py hero$h 2>&1 | tail -1
  rm -f ~/code/mano.raje.sh/public/hotair/breath/vol/hero$h/*.gz
  .venv/bin/python local/garage/3d/export_web.py hero$h 8 2>&1 | grep -v Warn
done
echo ALLDONE
