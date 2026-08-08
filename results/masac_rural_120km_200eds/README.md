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

| Métrica | Ep 1 | Plateau | MAPPO 200 EDs |
|---|---|---|---|
| Reward/passo | — | 0.34 | **0.83** |
| PDR | 56.7% | 51% | **84.3%** |
| Colisões | 68.0% | 74.4% | **22%** |
| Eficiência | — | 1.53 bps/J | **11.7 bps/J** |

## Conclusão

O MASAC convergiu em ~60 episódios mas em patamar inferior ao MAPPO.
Buffer com apenas 25% de ocupação (3720/15000) limita a diversidade de
experiências. Para resultados comparáveis ao MAPPO seria necessário rodar
por ~250+ episódios para encher o buffer.

O MAPPO (on-policy) mostrou-se mais eficaz neste cenário de alta densidade
ALOHA, pois atualiza a política de forma coordenada após cada rollout completo.

## Arquivos

```
masac_rural_120km_200eds/
├── training.log              ← todas as runs concatenadas
├── masac_training_curves.png ← curvas das 3 runs sobrepostas
├── plot_training.py          ← script para regenerar
├── tb_logs/                  ← eventos TensorBoard
└── README.md
```
