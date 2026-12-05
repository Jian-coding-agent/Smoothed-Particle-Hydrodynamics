#!/bin/bash
# Step time of HEAD and of the vacuum model on deck A (fp32, 20,000 steps; run it on an idle GPU).
# usage: timing.sh <dir>     (same layout as ident.sh: <dir>/bin/sph_head, <dir>/bin/sph_cav, <dir>/decks/)
S=$1
HEAD_BIN=${HEAD_BIN:-$S/bin/sph_head}; CAV_BIN=${CAV_BIN:-$S/bin/sph_cav}
t(){ local name=$1 bin=$2; shift 2; d=$S/runs/time_$name; rm -rf $d; mkdir -p $d
     (cd $d && env "$@" SPH_MAXSTEP=20000 SPH_OUTCADENCE=100000 $bin $S/decks/A_hold.sphbin --fp32 > log.txt 2>&1)
     printf "%-28s %s\n" "$name" "$(grep -o '[0-9.]* ms/step' $d/log.txt)"; }
for rep in 1 2; do
  t head_$rep                $HEAD_BIN
  t patched_off_$rep         $CAV_BIN
  t mode1_$rep               $CAV_BIN SPH_CAV=-99000,1
  t mode2_$rep               $CAV_BIN SPH_CAV=-99000
  t mode2_classify_once_$rep $CAV_BIN SPH_CAV=-99000 SPH_CAV_EVERY=1000000
done
