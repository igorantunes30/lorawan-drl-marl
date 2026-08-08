#!/bin/bash
# Treina os 6 modelos com checkpoint a cada 30 eps e depois avalia cada um.
# Uso: bash train_and_eval_all.sh

set -e
cd "$(dirname "$0")"

COMMON="--n-gateways 4 --radius 120000 --path-loss-exp 2.75 --shadowing 8.0"
COMMON="$COMMON --total-timesteps 30000 --save-every 30"
EVAL_EPISODES=20

echo "======================================================"
echo "  TREINAMENTO + AVALIAÇÃO — 6 modelos LoRaWAN"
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

# ── MASAC ──────────────────────────────────────────────────────────────────────
for N in 100 200 400; do
    echo ""
    echo ">>> MASAC $N EDs"
    python3 train_masac.py $COMMON --n-devices $N \
        --n-steps 30 --updates-per-step 5 \
        --buffer-size 5000 --batch-size 256 --lr 3e-4 \
        2>&1 | tee /tmp/lorawan_masac.log
    echo ">>> Avaliando MASAC $N EDs"
    python3 eval_models.py --algorithm masac --n-devices $N \
        --checkpoint results_masac/masac_lorawan.pt \
        --eval-episodes $EVAL_EPISODES $COMMON 2>&1
done

echo ""
echo "======================================================"
echo "  Resultados: src/lorawan/drl/results_eval/"
echo "======================================================"
