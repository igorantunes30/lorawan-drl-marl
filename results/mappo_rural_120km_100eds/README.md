# Resultados: MAPPO LoRaWAN — Rural 120km

## Configuração do Experimento

| Parâmetro | Valor |
|---|---|
| Algoritmo | MAPPO (Multi-Agent PPO) |
| End Devices | 100 |
| Gateways | 4 |
| Raio | 120 km |
| Canal | Log-Distance (n=2.75, rural) |
| Shadowing | σ = 8 dB (log-normal) |
| Protocolo | ALOHA (sem duty-cycle) |
| Episódios executados | 63 / 1000 |
| Steps por episódio | 30 |
| Step duration | 600 s |
| App period | 60 s |

## Resultados de Convergência

| Métrica | Ep 1 | Ep 63 | Plateau (μ ± σ) |
|---|---|---|---|
| Reward | 17.70 | 25.83 | **25.37 ± 0.36** |
| PDR | 65.8% | 88.6% | **86.4% ± 2.5%** |
| Throughput | 87.7 bps | 118.1 bps | **115.3 ± 3.3 bps** |
| Energia | 39.2 J | 10.4 J | **12.2 ± 1.5 J** |
| Colisões | 41.9% | 15.0% | **18.0% ± 3.3%** |

**Convergência em ~30 episódios.** Inclinação no plateau: +0.0012/ep (≈ 0).

## Arquivos

```
mappo_rural_120km/
├── training.log              ← log completo por episódio
├── mappo_training_curves.png ← curvas de aprendizado (6 métricas)
├── plot_training.py          ← script para regenerar o gráfico
├── tb_logs/                  ← eventos TensorBoard
│   └── events.out.tfevents.*
└── coverage/                 ← teste de cobertura por SF
    ├── urban.csv             ← PDR por distância (urbano, até 25km)
    ├── rural.csv             ← PDR por distância (rural, até 120km)
    ├── urban_pdr.png
    ├── rural_pdr.png
    └── comparison_all_sf.png
```

## Como visualizar o TensorBoard

```bash
tensorboard --logdir results/mappo_rural_120km/tb_logs --port 6006
```
