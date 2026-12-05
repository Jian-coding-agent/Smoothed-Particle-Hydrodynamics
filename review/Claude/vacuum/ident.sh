#!/bin/bash
# V5: byte-identity of the default path. HEAD and the patched build run with SPH_CAV
# unset for 10,001 steps; their result files are compared byte for byte.
# usage: ident.sh <dir> <tag>
#   <dir>/bin/sph_head   HEAD build      (or HEAD_BIN=...)
#   <dir>/bin/sph_cav    patched build   (or CAV_BIN=...)
#   <dir>/decks/         A_hold.sphbin, B_lift.sphbin from make_barometer.py
#   runs go to <dir>/runs/id_<tag>_*
S=$1; T=$2
HEAD_BIN=${HEAD_BIN:-$S/bin/sph_head}; CAV_BIN=${CAV_BIN:-$S/bin/sph_cav}
one(){ # name deck prec env...
  local name=$1 deck=$2 prec=$3; shift 3
  for b in head cav; do
    d=$S/runs/id_${T}_${name}_$b; rm -rf $d; mkdir -p $d
    (cd $d && env "$@" SPH_MAXSTEP=10001 SPH_OUTCADENCE=2500 $( [ $b = head ] && echo $HEAD_BIN || echo $CAV_BIN ) $S/decks/$deck.sphbin --$prec > log.txt 2>&1)
  done
  n=0; bad=0
  for f in $S/runs/id_${T}_${name}_head/result*.sphbin; do
    n=$((n+1)); cmp -s $f $S/runs/id_${T}_${name}_cav/$(basename $f) || bad=$((bad+1))
  done
  echo "$name: $n frames, $bad differ"
}
one A_fp32 A_hold fp32
one A_fp64 A_hold fp64
one A_literal_fp32 A_hold fp32 SPH_LITERALFLUID=1
one B_fp32 B_lift fp32
