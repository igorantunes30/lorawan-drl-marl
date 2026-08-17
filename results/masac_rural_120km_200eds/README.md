# Resultados: MASAC LoRaWAN — Rural 120km / 200 EDs

## Configuração Base

| Parâmetro | Valor |
|---|---|
| Algoritmo | MASAC (Multi-Agent Soft Actor-Critic) |
| End Devices | 200 |
| Gateways | 4 |
| Agentes | 400 (200 SF + 200 TxPower) |
| Raio | 120 km · Área: 45.239 km² |
| Canal | Log-Distance (n=2.75, rural) · σ=8 dB |
| Temperatura α | auto-tuning |

## Runs realizadas

| Run | n_steps | updates/step | lr | buffer | batch | learning_starts | Eps |
|---|---|---|---|---|---|---|---|
| 1 | 30 | 5 | 3e-4 | 5.000 | 256 | — | 54 |
| 2 | 30 | 2 | 1e-4 | 15.000 | 128 | 300 | 72 |
| 3 | **60** | **4** | 1e-4 | 15.000 | 128 | 300 | 62 |

## Resultados (Run 3 — melhor configuração)

| Métrica | Ep 1 | Plateau |
|---|---|---|
| Reward/passo | — | 0.34 |
| PDR | 56.7% | 51% |
| Colisões | 68.0% | 74.4% |
| Eficiência | — | 1.53 bps/J |

## Conclusão

O MASAC convergiu em ~60 episódios, mas em um patamar de PDR/eficiência
baixo. O buffer ficou com apenas 25% de ocupação (3720/15000) ao final das
runs, limitando a diversidade de experiências disponíveis para as
atualizações. Seriam necessários provavelmente ~250+ episódios adicionais
para encher o buffer e permitir uma avaliação mais conclusiva.

## Arquivos

```
masac_rural_120km_200eds/
├── training.log              ← todas as runs concatenadas
├── masac_training_curves.png ← curvas das 3 runs sobrepostas
├── plot_training.py          ← script para regenerar
├── tb_logs/                  ← eventos TensorBoard
└── README.md
```
