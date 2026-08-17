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

| Métrica | Ep 1 | Plateau |
|---|---|---|
| Reward/passo | 0.6155 | **0.5679** |
| PDR | 70.8% | **67.9%** |
| Colisões | 46.6% | **48.8%** |
| Eficiência | — | **2.24 bps/J** |

## Conclusão

O MASAC convergiu em ~40 episódios, mas em plateau estável abaixo do reward
inicial (0.5679 vs 0.6155 no Ep 1) — indício de mínimo local. A taxa de
colisões alta (~49%) sugere que os agentes não conseguiram coordenar o
acesso ao canal, padrão consistente com o observado em 200 e 400 EDs
(off-policy com buffer pequeno frente ao número de agentes).

## Arquivos

```
masac_rural_120km_100eds/
├── training.log              ← 67 episódios
├── masac_training_curves.png ← curvas de aprendizado
├── plot_training.py          ← script para regenerar
├── tb_logs/                  ← eventos TensorBoard
└── README.md
```
