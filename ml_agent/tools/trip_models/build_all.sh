#!/bin/bash
# usage: tools/trip_models/build_all.sh <build workers> <pack processes> <cell limit> <Map> ...      (run from ml_agent)
# The offline motion model of each map for the trip search (nav/trip_search), then its run-time tables <models>/<Map>.kpack.
# Cell size: the SMALLEST whole factor (env CXS, default '1 2 3 4') that keeps the model under <cell limit> cells; the same rule for
# every map. 2026-12-28: nine hunt maps were built at factor 1 (69 thousand - 1.5 million cells), Bowl at factor 3 (CXS=3, 1.39 million
# cells; at factor 1 it was stopped at 11.9 million). A map that is already built is skipped.
# Models folder: env PQ_TRIP_MODELS, default ~/pq_trip_models (the folder nav/trip_search reads). The full model <Map>.npz stays
# beside the tables; the game only needs the .kpack folder.
# Measured 12-28 with 16 build workers: 1 - 15 minutes a map to build, then the tables; no game and no sim batch alongside (memory).
# Needs the spawn journal dynamics_reports/overnight_20261026/spawn1_explore_candidate (the start state template of the map).
NW=$1; NPK=$2; LIM=$3; shift 3
K=${PQ_TRIP_MODELS:-$HOME/pq_trip_models}; mkdir -p "$K"
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
for m in "$@"; do
  if [ ! -s "$K/$m.npz" ]; then
    for cx in ${CXS:-1 2 3 4}; do
      echo "BUILD START $m cell size $cx $(date +%H:%M)"
      K_CX=$cx python -u tools/trip_models/build_model.py $m "$K/$m.cx$cx.npz" $NW $LIM > "$K/build_cx${cx}_$m.log" 2>&1 || { echo "BUILD FAILED $m $(date +%H:%M): $(tail -1 "$K/build_cx${cx}_$m.log" | cut -c1-200)"; continue 2; }
      echo "  $(tail -1 "$K/build_cx${cx}_$m.log" | cut -c1-200)"
      if tail -1 "$K/build_cx${cx}_$m.log" | grep -q "^DONE"; then mv "$K/$m.cx$cx.npz" "$K/$m.npz"; break; fi
      mv "$K/$m.cx$cx.npz" "$K/$m.cx$cx.over.npz"
    done
  fi
  [ -s "$K/$m.npz" ] || { echo "NO MODEL $m"; continue; }
  if [ ! -s "$K/$m.kpack/meta.npy" ]; then
    echo "PACK START $m $(date +%H:%M)"
    python -u tools/trip_models/pack_model.py "$K/$m.npz" $NPK > "$K/pack_$m.log" 2>&1 && echo "PACK DONE $m $(date +%H:%M): $(tail -1 "$K/pack_$m.log" | cut -c1-200)" || echo "PACK FAILED $m $(date +%H:%M): $(tail -1 "$K/pack_$m.log" | cut -c1-200)"
  fi
done
echo "ALL BUILDS DONE $(date +%H:%M)"
