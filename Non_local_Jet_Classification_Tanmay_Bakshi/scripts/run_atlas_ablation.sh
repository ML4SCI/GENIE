#!/usr/bin/env bash
# ATLAS (pileup) ablation: persistence pruning delta x simplex level, r = 0.1, pT 1100-1350 GeV.
# Same budget as the clean ablation (runs/ablation): <=5 epochs, patience 2, seed 0, test once.
#   A: ranks 0,1   no pruning        B: ranks 0,1,2 no pruning
#   C/D/E: ranks 0,1,2 with delta = 0.5 / 1.0 / 2.0
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=runs/atlas_ablation
mkdir -p "$OUT"
LOG="$OUT/ablation.log"

echo "waiting for fetch_atlas.py to finish..." | tee -a "$LOG"
while pgrep -f fetch_atlas.py >/dev/null; do sleep 30; done

# 1) preprocess the four variants in parallel (train 50k/class, val 5k/class, test 15k/class)
for v in none d0.5 d1.0 d2.0; do
  case $v in none) PRUNE="";; *) PRUNE="--prune-delta ${v#d}";; esac
  d=data_atlas/pt1100-1350_r0.1_$v
  if [ ! -f "$d/test.npz" ]; then
    $PY preprocess_atlas.py --radius 0.1 $PRUNE --out "$d" > "$OUT/preprocess_$v.log" 2>&1 &
    # the unpruned set is ~5x larger (18 GB RAM machine): build it alone, the pruned three in parallel
    if [ "$v" = none ]; then wait; fi
  fi
done
wait
echo "preprocessing done" | tee -a "$LOG"
grep -h '^train\|^val\|^test' "$OUT"/preprocess_*.log | cut -c1-200 | tee -a "$LOG"

# 2) training runs, sequential (each uses 4 loader workers)
run () {  # name data ranks
  echo "=== $1 (data $2, ranks $3)" | tee -a "$LOG"
  $PY train_simplicial.py --model sccnn --data "$2" --ranks "$3" --epochs 5 --patience 2 \
      --workers 4 --test --out "$OUT/$1" 2>&1 | tee -a "$LOG"
}
run A_edges_none  data_atlas/pt1100-1350_r0.1_none 0,1
run C_tri_d0.5    data_atlas/pt1100-1350_r0.1_d0.5 0,1,2
run D_tri_d1.0    data_atlas/pt1100-1350_r0.1_d1.0 0,1,2
run E_tri_d2.0    data_atlas/pt1100-1350_r0.1_d2.0 0,1,2
run B_tri_none    data_atlas/pt1100-1350_r0.1_none 0,1,2   # slowest last
echo "ALL DONE" | tee -a "$LOG"
