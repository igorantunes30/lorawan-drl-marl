# Resultados: MAPPO LoRaWAN — Rural 120km / 400 EDs

## Configuração do Experimento

| Parâmetro | Valor |
|---|---|
| Algoritmo | MAPPO (Multi-Agent PPO) |
| End Devices | **400** |
| Gateways | 4 |
| Agentes | 800 (400 SF + 400 TxPower) |
| Raio | 120 km |
| Canal | Log-Distance (n=2.75, rural) |
| Shadowing | σ = 8 dB (log-normal) |
| Protocolo | ALOHA (sem duty-cycle) |
| Episódios executados | 249 |
| Steps por episódio | 30 |

## Resultados

| Métrica | Ep 1 | Ep 249 | Últimos 20 (μ ± σ) |
|---|---|---|---|
| Reward | +11.93 | +22.41 | **22.20 ± 0.29** |
| PDR | 43.9% | 73.9% | ~74% |
| Colisões | 85.6% | 42.3% | ~43% |
| Energia | 136.0 J | 34.7 J | ~37 J |

**Treinamento interrompido em 249 episódios — ainda em aprendizado.**

## Comparativo entre experimentos

| Métrica | 100 EDs | 200 EDs | 400 EDs |
|---|---|---|---|
| Reward plateau | 25.37 ± 0.36 | 25.01 ± 0.17 | 22.20 ± 0.29 (parcial) |
| PDR plateau | 86.4% | 84.3% | ~74% (parcial) |
| Colisões | 18% | 22% | ~43% (parcial) |
| Throughput | ~115 bps | ~225 bps | ~395 bps |
| Ep para convergir | ~30 | ~140 | >249 (não convergiu) |

## Arquivos

```
mappo_rural_120km_400eds/
├── training.log              ← log completo (249 episódios)
├── mappo_training_curves.png ← curvas de aprendizado (6 métricas)
├── plot_training.py          ← script para regenerar o gráfico
├── tb_logs/                  ← eventos TensorBoard
└── README.md
```
