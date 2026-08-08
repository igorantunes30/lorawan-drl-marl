# Resultados: MAPPO LoRaWAN — Rural 120km / 200 EDs

## Configuração do Experimento

| Parâmetro | Valor |
|---|---|
| Algoritmo | MAPPO (Multi-Agent PPO) |
| End Devices | **200** |
| Gateways | 4 |
| Agentes | 400 (200 SF + 200 TxPower) |
| Raio | 120 km |
| Canal | Log-Distance (n=2.75, rural) |
| Shadowing | σ = 8 dB (log-normal) |
| Protocolo | ALOHA (sem duty-cycle) |
| Episódios executados | 171 |
| Steps por episódio | 30 |

## Resultados por Fase

| Fase | Reward | PDR | Colisões | Energia |
|---|---|---|---|---|
| Ep 1–20 (exploração) | 14.50 | 56.3% | 65.2% | 74.4 J |
| Ep 21–80 (aprendizado inicial) | ~19.4 | ~68% | ~45% | ~41 J |
| Ep 81–130 (aceleração) | ~23.8 | ~81% | ~29% | ~24 J |
| **Ep 141–171 (plateau)** | **24.98** | **84.3%** | **22%** | **18 J** |

**Convergência em ~140 episódios** (vs ~30 ep com 100 EDs).  
Inclinação no plateau: −0.00036/ep ≈ 0 → **CONVERGIDO**.

## Comparativo com 100 EDs

| Métrica | 100 EDs | 200 EDs |
|---|---|---|
| Reward plateau | 25.37 ± 0.36 | 25.01 ± 0.17 |
| PDR | 86.4% | 84.3% |
| Colisões | 18.0% | 22.0% |
| Throughput | ~115 bps | **~225 bps** |
| Ep para convergir | ~30 | **~140** |

## Arquivos

```
mappo_rural_120km_200eds/
├── training.log              ← log completo (171 episódios)
├── mappo_training_curves.png ← curvas de aprendizado (6 métricas)
├── plot_training.py          ← script para regenerar o gráfico
├── tb_logs/                  ← eventos TensorBoard
└── README.md
```

## Visualizar TensorBoard

```bash
tensorboard --logdir results/mappo_rural_120km_200eds/tb_logs --port 6006
```
