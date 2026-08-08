# Resultados: MASAC LoRaWAN — Rural 120km / 100 EDs

## Configuração (mesma do MASAC 400 EDs que aprendeu)

| Parâmetro | Valor |
|---|---|
| Algoritmo | MASAC (Multi-Agent Soft Actor-Critic) |
| End Devices | 100 |
| Gateways | 4 |
| Agentes | 200 (100 SF + 100 TxPower) |
| Raio | 120 km |
| Canal | Log-Distance (n=2.75, rural) · σ=8 dB |
| n_steps | 30 |
| updates/step | 5 |
| buffer_size | 5.000 |
| batch_size | 256 |
| lr | 3e-4 |
| Temperatura α | auto-tuning |
| Episódios | 67 |

## Resultados

| Métrica | Ep 1 | Plateau | MAPPO 100 EDs | Razão |
|---|---|---|---|---|
| Reward/passo | 0.6155 | **0.5679** | 0.8457 | 67% |
| PDR | 70.8% | **67.9%** | 86.4% | 79% |
| Colisões | 46.6% | **48.8%** | 18.0% | — |
| Eficiência | — | **2.24 bps/J** | 9.05 bps/J | 25% |

## Conclusão

O MASAC convergiu em ~40 episódios em plateau estável mas 33% abaixo do MAPPO.
Padrão consistente com 200 e 400 EDs: MASAC atinge ~67% do MAPPO neste cenário.

O canal ALOHA cooperativo favorece o MAPPO (on-policy) que coordena a política
completa a cada rollout, vs MASAC (off-policy) que aprende de experiências mistas
do passado — menos eficaz para reduzir colisões em redes densas.

## Arquivos

```
masac_rural_120km_100eds/
├── training.log              ← 67 episódios
├── masac_training_curves.png ← curvas de aprendizado
├── plot_training.py          ← script para regenerar
├── tb_logs/                  ← eventos TensorBoard
└── README.md
```
