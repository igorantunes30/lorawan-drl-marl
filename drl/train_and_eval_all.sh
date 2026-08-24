#!/bin/bash
# Treina os 3 modelos MAPPO (100/200/400 EDs) com checkpoint a cada 30 eps e depois avalia cada um.
# Uso: bash train_and_eval_all.sh

set -e
cd "$(dirname "$0")"

COMMON="--n-gateways 4 --radius 120000 --path-loss-exp 2.75 --shadowing 8.0"
COMMON="$COMMON --total-timesteps 30000 --save-every 30"
EVAL_EPISODES=20

echo "======================================================"
echo "  TREINAMENTO + AVALIAÇÃO — 3 modelos MAPPO LoRaWAN"
echo "======================================================"

# ── MAPPO ──────────────────────────────────────────────────────────────────────
for N in 100 200 400; do
    echo ""
    echo ">>> MAPPO $N EDs"
    python3 train_mappo.py $COMMON --n-devices $N 2>&1 | tee /tmp/lorawan_mappo.log
    echo ">>> Avaliando MAPPO $N EDs"
    python3 eval_models.py --algorithm mappo --n-devices $N \
        --checkpoint results_mappo/mappo_lorawan.pt \
        --eval-episodes $EVAL_EPISODES $COMMON 2>&1
done

echo ""
echo "======================================================"
echo "  Resultados: src/lorawan/drl/results_eval/"
echo "======================================================"
