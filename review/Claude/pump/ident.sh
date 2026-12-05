#!/bin/bash
# V6: with SPH_CAV and SPH_ROTOR_RAMP unset, the patched solver must give the
# same fluid records as HEAD.  The wall pressure is compared too, but HEAD
# accumulates it with atomicAdd, so its last bits differ between two runs of
# the same binary (fcmp.py prints the spread).  Adami + rotor is expected to
# differ: that is the C27 sign fix.
#
# usage: ident.sh <head_bin> <patched_bin> <deck> <workdir> [steps]
#        BARO=1 ident.sh ...   a deck without a rotor (the barometer decks of
#                              vacuum/make_barometer.py): fp32, fp64, literal
# (vacuum/ident.sh compares whole files with cmp; in this tree the wall
#  pressure is not deterministic, so it would flag every frame.)
# Build both at the deck's resolution, e.g. for pump_v6
#   nvcc -ccbin g++-11 -O3 -std=c++17 --fmad=true -arch=sm_89 \
#        -DSPH_HSML=0.005 -DSPH_DT=0.000005 -I<src> <src>/sph_kernels.cu <src>/sph_host.cu -o <bin>
HB=$1; FB=$2; DECK=$3; W=$4; STEPS=${5:-3001}
HERE=$(cd "$(dirname "$0")" && pwd)
ROT="SPH_ROTOR=0.02,0.20,-0.36,0,1,0,70 SPH_ROTOR_TAG=-3"
one() {   # name precision env...
    local name=$1 prec=$2; shift 2
    for b in head fix; do
        local d=$W/${name}_$b bin=$HB; [ $b = fix ] && bin=$FB
        rm -rf "$d"; mkdir -p "$d"
        (cd "$d" && env "$@" SPH_MAXSTEP=$STEPS SPH_OUTCADENCE=1000 "$bin" "$DECK" --$prec > log.txt 2>&1)
    done
    local n=0 bad=0 last=""
    for f in "$W/${name}_head"/result*.sphbin; do
        n=$((n + 1))
        last=$(python3 "$HERE/fcmp.py" "$f" "$W/${name}_fix/$(basename "$f")") || bad=$((bad + 1))
    done
    echo "$name: $n frames, $bad with header/fluid/wall-position differences; last: $last"
}
if [ "${BARO:-0}" = 1 ]; then
    one fp32         fp32
    one fp64         fp64
    one literal_fp32 fp32 SPH_LITERALFLUID=1
    exit 0
fi
one legacy_rotor   fp32 $ROT
one adami_static   fp32 SPH_WALL_BC=adami
one adami_rotor    fp32 SPH_WALL_BC=adami $ROT      # differs: C27
one legacy_fp64    fp64
one literal_fp32   fp32 SPH_LITERALFLUID=1
