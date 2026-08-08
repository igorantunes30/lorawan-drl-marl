# Resultados: MASAC LoRaWAN — Rural 120km / 400 EDs

## Configuração

| Parâmetro | Valor |
|---|---|
| Algoritmo | MASAC (Multi-Agent Soft Actor-Critic) |
| End Devices | 400 |
| Gateways | 4 |
| Agentes | 800 (400 SF + 400 TxPower) |
| Raio | 120 km · Área: 45.239 km² |
| Canal | Log-Distance (n=2.75, rural) · σ=8 dB |
| Replay buffer | 5.000 transições |
| Batch size | 256 |
| Updates/step | 5 |
| τ (soft update) | 0.005 |
| Temperatura α | auto-tuning |
| Episódios | 153 (interrompido) |

## Resultados

| Métrica | Ep 1 | Ep 153 | Últimos 10 (μ ± σ) |
|---|---|---|---|
| Reward | +7.03 | +10.20 | 9.18 ± 0.72 |
| PDR | 28.6% | 37.1% | ~35% |
| Colisões | 95.0% | 88.8% | ~90% |

**Treinamento interrompido em 153 episódios — ainda em fase inicial de aprendizado.**

## Comparativo MASAC vs MAPPO (400 EDs)

| Métrica | MAPPO (Ep 1) | MASAC (Ep 1) |
|---|---|---|
| Reward | +11.93 | +7.03 |
| PDR | 43.9% | 28.6% |
| Colisões | 85.6% | 95.0% |

MASAC começa mais devagar (política inicial aleatória com temperatura alta),
mas o replay buffer e as 5 atualizações/passo devem acelerar o aprendizado
nas próximas centenas de episódios.

## Arquivos

```
masac_rural_120km_400eds/
├── training.log              ← 153 episódios
├── masac_training_curves.png ← curvas de aprendizado
├── plot_training.py          ← script para regenerar
├── tb_logs/                  ← eventos TensorBoard
└── README.md
```
