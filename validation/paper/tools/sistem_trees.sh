#!/usr/bin/env bash
# SISTEM reference samples for the copy-number tree benchmark (Fig 4E, fig4_trees.py sistem).
#
#   validation/paper/tools/sistem_trees.sh <selected|neutral> <seed> [n_cells]
#
# Grows one well-mixed SISTEM population and samples n_cells (default 300) cells from it, through Harald's
# wrapper in Cellmates-dev (experiments/sistem_hdp_chisel_medicc2_comparison/scripts/simulate_sistem_arm.py),
# called unchanged. The parameters are that study's final ones (config_sim_final.yaml: driver config
# fd1e3_cn002, setting_defaults, passenger tier fp01, 5 Mb bins, hybrid selection, LOH guard) with two
# changes: the population is capped at CAPACITY cells (20,000 by default, near the 15,000 cancer cells of a
# preview-tier iscc tumour, against the study's 200,000), and "neutral" sets both driver coefficients to 0.
# min_detectable above the cap runs every population to t_max, as the study's "geK" setting does.
# STOP_AT sets min_detectable instead: with CAPACITY well above it, the population stops the first time it
# reaches STOP_AT cells, a growth-only run like an iscc tumour grown to its target size.
#
# Environment: CELLMATES_DEV (default: ../Cellmates-dev beside the iscc checkout), SISTEM_PY (the SISTEM
# env's python), SISTEM_OUT (default analysis_data/cn-trees/sistem), CAPACITY, T_MAX, STOP_AT.
set -euo pipefail
sel=${1:?selected or neutral}; seed=${2:?seed}; n=${3:-300}
here=$(cd "$(dirname "$0")/../../.." && pwd)
cmd=${CELLMATES_DEV:-$here/../Cellmates-dev}
py=${SISTEM_PY:-/opt/anaconda3/envs/SISTEM/bin/python}
out=${SISTEM_OUT:-$here/analysis_data/cn-trees/sistem}
cap=${CAPACITY:-20000}; tmax=${T_MAX:-6000}; stop=${STOP_AT:-$((cap * 10))}
case $sel in
  selected) coef=(--param CN_coeff=0.02 --param SNV_coeff=0.1) ;;
  neutral)  coef=(--param CN_coeff=0.0 --param SNV_coeff=0.0) ;;
  *) echo "selection must be selected or neutral" >&2; exit 2 ;;
esac
wrap=$cmd/experiments/sistem_hdp_chisel_medicc2_comparison/scripts/simulate_sistem_arm.py
pop=$out/_pop/$sel/seed$seed; sim=$out/${sel}_seed$seed/sim
mkdir -p "$pop" "$sim"
export MPLBACKEND=Agg PYTHONPATH="$cmd/src:${PYTHONPATH:-}"
if [ ! -s "$pop/gs.pkl" ]; then
  "$py" "$wrap" --stage population --pop-dir "$pop" --seed "$seed" --num-samples "$n" --coverage 0.5 \
    --lorenz-y 0.5 --region-len 5000000 --num-chroms 22 --t-max "$tmax" --selection-model hybrid \
    --arm-chrom-guard loh "${coef[@]}" \
    --param focal_driver_rate=0.001 --param arm_rate=0.0001 --param chromosomal_rate=0.00005 \
    --param WGD_rate=0.0 --param SNV_driver_rate=0.0005 --param length_mean=1.5 --param mag_mean=1.2 \
    --param focal_gain_rate=0.70 --param chrom_dup_rate=0.5 --param min_mut_fraction=0.005 \
    --param capacities="$cap" --param min_detectable=$stop > "$pop/stage.log" 2>&1
fi
if [ ! -s "$sim/cell_tree.nwk" ]; then
  "$py" "$wrap" --stage sample --pop-dir "$pop" --out-dir "$sim" --seed "$seed" --num-samples "$n" \
    --bin-size 5000000 --sampling proportional --focal-pass-rate 0.01 --snv-pass-rate 0.01 > "$sim/stage.log" 2>&1
fi
echo "$sim"
