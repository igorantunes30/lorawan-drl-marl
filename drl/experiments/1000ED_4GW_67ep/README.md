# Experimento: 1000 EDs | 4 GWs | 67 episódios

## Configuração
- End Nodes: 1000
- Gateways: 4 (anel em R/2 = 2500m)
- Agentes MAPPO: 2000
- n_steps: 30
- γ: 0.99
- lr: 0.0003
- α (throughput): 1.0
- β (energia): 1.0
- Total timesteps configurados: 90.000 (3000 ep) — interrompido em ep 67

## Recompensa
r = α·Tput_norm − β·Energy_norm  (normalização Max-Min)

## Resultados Finais (ep 67)
- Recompensa: +11.237
- Throughput norm: 0.372  (~496 bps de 1333 bps max)
- Energia norm:    0.095  (~180 J de 1293 J max)
- Eficiência:      3.92 Tput_n/E_n

## Observações
- Convergência rápida: ep 1→67 reduziu energia de 681 J → 180 J (−74%)
- Throughput subiu de 117 bps → 496 bps (+324%)
- Política estável a partir de ep ~35
- Modelo não salvo (interrompido antes do término — requer novo treino para checkpoint)
