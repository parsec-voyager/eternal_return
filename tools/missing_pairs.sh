#!/bin/zsh
# Missing view, two versions flown back to back: a flight plan flown --realtime with tools/probes/missing_view.py on
# a base tree and a changed tree in turn, RUNS times each, and the flights with a sample over SPIKE % of the view
# missing counted. For changes to the tick's speed or the builds' order: a short spike (the floor not yet rebuilt just
# after a loop) can come in a third of the flights or fewer, so one flight a side misses it and a mean hides it.
#
#     tools/missing_pairs.sh <out dir> <base tree> <changed tree> <map.blend> <plan.json>
#     RUNS=8 SPIKE=10 CORE=<folder> tools/missing_pairs.sh ...   (CORE: an eternal_return_core unpacked there, both sides)
#     BASE_CORE=<folder> CORE=<folder> tools/missing_pairs.sh ...  (the base on one core, the change on another: a change
#                                                                    to the core and the add-on, against the core shipped)
#
# A tree is a checkout of this repo (git worktree add <dir> <commit>). One line a flight; the counts at the end.
set -u
out=${1:A}; base=${2:A}; changed=${3:A}; map=${4:A}; plan=${5:A}
runs=${RUNS:-8}; spike=${SPIKE:-10}
BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
typeset -A cores
cores=(base "${BASE_CORE:-${CORE:-}}" changed "${CORE:-}")
system=()
if [[ -n ${CORE:-}${BASE_CORE:-} ]]; then system=(--python-use-system-env); fi
caffeinate -i -w $$ &!
mkdir -p $out
typeset -A spikes
spikes=(base 0 changed 0)
for k in $(seq $runs); do
    for side in base changed; do
        tree=${(P)side}
        core=()
        [[ -n $cores[$side] ]] && core=(env PYTHONPATH=${cores[$side]:A})
        # Flown only with the machine quiet enough (realtime numbers are the machine's as much as the code's)
        until sysctl -n vm.loadavg | awk '{exit !($2 < 3.0)}'; do sleep 10; done
        flight=$out/${side}_$k
        mkdir -p $flight
        (cd $tree && MISSING_OUT=$flight MISSING_EVERY=90 $core tools/guard.sh 7000 $BLENDER -b $map $system \
            --python tools/flight_sim.py -- $plan --out $flight --every 100000 --size 800x450 --addon working --timing \
            --realtime --probe tools/probes/missing_view.py > $flight.out 2>&1)
        worst=$(grep '^MISSING t=' $flight.out | awk '{sub("%", "", $4); if ($4 + 0 > w) {w = $4 + 0; t = $2}} END {print w + 0, t}')
        if awk -v w=${worst%% *} -v s=$spike 'BEGIN {exit !(w > s)}'; then spikes[$side]=$(( spikes[$side] + 1 )); fi
        echo "$side $k: worst ${worst%% *}% at ${worst#* } | $(grep '^MISSING [0-9]' $flight.out | grep -o 'mean [0-9.]*%') | $(grep -c Traceback $flight.out) tracebacks"
    done
done
echo "== flights with a sample over $spike%: base $spikes[base] of $runs, changed $spikes[changed] of $runs"
