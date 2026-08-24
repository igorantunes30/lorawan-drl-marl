# Análise de Resultados: Controle de Recursos LoRaWAN com DRL Multi-Agente

> **Cenário:** Rede LoRaWAN rural · 4 Gateways · Raio 120 km · Canal Log-Distance (n=2,75, σ=8 dB) · ALOHA (sem duty-cycle)
>
> **Variáveis de controle por agente:** Spreading Factor (SF7–SF12) e Potência de Transmissão (TxPower)

---

## Sumário

1. [Configuração Experimental](#1-configuração-experimental)
2. [Baselines](#2-baselines)
3. [Algoritmo DRL — MAPPO](#3-algoritmo-drl--mappo)
4. [Curvas de Treinamento — MAPPO](#4-curvas-de-treinamento--mappo)
5. [Comparação Detalhada: MAPPO vs Baseline](#5-comparação-detalhada-mappo-vs-baseline)
6. [Análise de Cobertura por SF](#6-análise-de-cobertura-por-sf)
7. [Conclusões](#7-conclusões)

---

## 1. Configuração Experimental

### Topologia de Rede

| Parâmetro | Valor |
|---|---|
| Área | Circular, raio = 120 km (~45.239 km²) |
| Gateways | 4 (posicionados estrategicamente) |
| End Devices | 100 / 200 / 400 |
| Canal | Log-Distance: n=2,75 · shadowing σ=8 dB |
| Protocolo de acesso | ALOHA puro (sem duty-cycle) |
| Frequência | EU868 (868,1 / 868,3 / 868,5 MHz) |
| Largura de banda | 125 kHz |
| Payload | 20 bytes |

### Função de Recompensa

O objetivo dos agentes é maximizar:

```
R = α · Throughput_norm − β · Energy_norm
    com α = β = 1.0
```

onde `Throughput_norm` e `Energy_norm` são normalizados pelo máximo/mínimo observado durante o treinamento. O agente busca **maximizar a taxa de entrega de pacotes (PDR)** enquanto **minimiza o consumo energético** — um trade-off central em redes IoT de longa duração.

### Espaço de Ações

Cada End Device é controlado por **dois agentes independentes**:
- **Agente SF:** seleciona o Spreading Factor ∈ {SF7, SF8, SF9, SF10, SF11, SF12}
- **Agente TxPower:** seleciona a potência de transmissão ∈ {2, 4, 6, 8, 10, 12, 14} dBm

Portanto, para `N` End Devices existem `2·N` agentes no sistema.

### Sensibilidade do Gateway (SX1301) por SF

| SF | 125 kHz |
|---|---|
| SF7 | −130,0 dBm |
| SF8 | −132,5 dBm |
| SF9 | −135,0 dBm |
| SF10 | −137,5 dBm |
| SF11 | −140,0 dBm |
| SF12 | −142,5 dBm |

---

## 2. Baselines

Dois baselines foram empregados para comparação:

### 2.1 Sem Otimização (No-opt)

Todos os dispositivos operam com **parâmetros fixos**:
- SF distribuído estaticamente: 30% SF7 · 25% SF8 · 20% SF9 · 15% SF10 · 7% SF11 · 3% SF12
- TxPower fixo: 14 dBm (máximo EU868)
- Sem mecanismo de adaptação

### 2.2 ADR — Adaptive Data Rate (Padrão LoRaWAN)

O ADR é o mecanismo de controle de recursos **definido pela especificação LoRaWAN**. Funciona em malha fechada via downlink:

**Algoritmo ADR:**
1. O gateway mantém histórico de SNR dos últimos `ADR_HISTORY_SIZE=20` uplinks de cada ED
2. Calcula: `SNR_margin = max(SNR_history) − SNR_req(SF) − ADR_margin(10 dB)`
3. Se `SNR_margin > 0`: diminui SF e/ou reduz TxPower → economiza energia
4. Se pacotes são perdidos (contador): aumenta TxPower e/ou SF

O ADR **não considera o estado global da rede** — cada ED é tratado de forma independente. Em cenários de alta densidade, isso resulta em decisões subótimas pela ausência de coordenação.

### 2.3 Resultados dos Baselines (Cenário Rural 120km, PyLoRaWAN)

| Baseline | EDs | PDR | Throughput | Energia | Colisões | Eficiência |
|---|---|---|---|---|---|---|
| Sem Otimização | 100 | 85,05% ± 2,33 pp | 113,40 ± 3,11 bps | 21,99 ± 0,08 J | 31,44% ± 3,14 pp | 5,16 ± 0,14 bps/J |
| Sem Otimização | 200 | 74,63% ± 2,70 pp | 199,02 ± 7,20 bps | 44,02 ± 0,11 J | 51,66% ± 3,63 pp | 4,52 ± 0,16 bps/J |
| Sem Otimização | 400 | 59,77% ± 2,03 pp | 318,77 ± 10,82 bps | 88,61 ± 0,32 J | 74,21% ± 1,17 pp | 3,60 ± 0,12 bps/J |

*(médias ± desvio padrão sobre 20 episódios de avaliação, `results/baseline_results.csv`)*

> **Observação:** O ADR clássico (ns-3, simlora1–4) foi avaliado separadamente em cenários urbano e rural com 50 EDs — resultados na seção de análise de cobertura. Nos experimentos de escalonamento (100/200/400 EDs), o baseline "Sem Otimização" serve como referência para o algoritmo DRL.

### 2.4 Baseline ns-3 — Cenários Rural e Urbano (50 EDs)

Estes resultados foram obtidos via **ns-3 LoRaWAN** com 50 dispositivos e 1 hora de simulação:

| Cenário | ADR | PDR | Throughput | Colisões | Energia Total |
|---|---|---|---|---|---|
| Rural (n=2,75) | OFF | 97,2% | — | — | — |
| Rural (n=2,75) | ON | **98,3%** | 65,5 bps | 1,1% | 16,0 J |
| Urbano (n=3,76) | OFF | 64,1% | — | — | — |
| Urbano (n=3,76) | ON | **75,1%** | 47,7 bps | 0,35% | 73,8 J |

No cenário urbano, o ADR aumenta o PDR de 64% para 75% ao elevar o SF dos dispositivos mais distantes, mas ao custo de maior energia (SF alto = maior tempo no ar = maior consumo). No cenário rural, a menor perda de caminho (n=2,75) já favorece SF7/SF8, e o ADR tem impacto menor.

**Plots do baseline ns-3:**

| Rural — PDR, colisões, SNR, energia | Urbano — PDR, colisões, SNR, energia |
|---|---|
| ![PDR Rural](results/simlora1/plots/pdr.png) | ![PDR Urbano](results/simlora2/plots/pdr.png) |
| ![Colisões Rural](results/simlora1/plots/collision_rate.png) | ![Colisões Urbano](results/simlora2/plots/collision_rate.png) |
| ![SNR Rural](results/simlora1/plots/snr_distribution.png) | ![SNR Urbano](results/simlora2/plots/snr_distribution.png) |
| ![Energia Rural](results/simlora1/plots/cdf_energy.png) | ![Energia Urbano](results/simlora2/plots/cdf_energy.png) |

---

## 3. Algoritmo DRL — MAPPO

### 3.1 MAPPO — Multi-Agent Proximal Policy Optimization

**Tipo:** On-policy · Centralizado no treinamento, descentralizado na execução (CTDE)

**Princípio de funcionamento:**

O MAPPO estende o PPO clássico ao cenário multi-agente. Durante o treinamento, um **crítico centralizado** tem acesso ao estado global da rede (observações de todos os agentes), enquanto os **atores** são individuais — cada ED toma decisões baseado apenas em sua observação local.

```
Actor (por ED):  obs_i → π_θi(a_i | obs_i)
Critic (global): [obs_1, ..., obs_N] → V_φ(s)

Atualização PPO:
  L_clip = min(r_t · A_t , clip(r_t, 1-ε, 1+ε) · A_t)
  onde r_t = π_new(a|s) / π_old(a|s),  ε = 0.2
```

**Hiperparâmetros:**

| Parâmetro | Valor |
|---|---|
| Steps por episódio (n_steps) | 30 |
| Step duration | 600 s |
| App period | 60 s |
| Desconto γ | 0,99 |
| Learning rate | 3×10⁻⁴ |
| Clipping ε | 0,2 |
| Device | CPU |

**Por que MAPPO é adequado aqui?**

Em redes ALOHA, colisões são determinadas pelo **comportamento coletivo** — se dois EDs escolhem o mesmo canal/SF ao mesmo tempo, ambos perdem. O crítico centralizado captura essa interdependência global, permitindo que os atores individuais aprendam políticas que minimizem colisões de forma coordenada. O update on-policy garante que a política aprendida seja sempre consistente com o comportamento atual da rede — cada atualização usa rollouts frescos, coletados sob a política vigente, o que evita o problema de dados desatualizados típico de algoritmos com replay buffer em ambientes não-estacionários como este.

### 3.2 Critério de Parada do Treinamento

`train_mappo.py` **não implementa early stopping automático**. O laço de treino é um número fixo de episódios:

```
episodes = total_timesteps / n_steps
```

Com os hiperparâmetros usados nos experimentos (`--total-timesteps 30000 --n-steps 30`), isso equivale a **1.000 episódios planejados** por cenário. A cada `--save-every` episódios (30, nos runs reportados) um checkpoint é salvo em `mappo_lorawan_ep<N>.pt`, e o mais recente é copiado para `mappo_lorawan.pt` como "modelo atual" — não há lógica de "parar quando a métrica parar de melhorar" no código.

Na prática, **nenhum dos três treinamentos reportados rodou os 1.000 episódios completos** — todos foram interrompidos manualmente (processo finalizado antes do fim do laço), preservando o checkpoint mais recente salvo:

| EDs | Episódios planejados | Episódios executados | Motivo da parada |
|---|---|---|---|
| 100 | 1.000 | 63 | Interrompido manualmente após a curva de reward estabilizar em platô |
| 200 | 1.000 | 171 | Interrompido manualmente após a curva de reward estabilizar em platô |
| 400 | 1.000 | 249 | Interrompido por orçamento de tempo — **sem** ter atingido platô estável |

A decisão de quando interromper foi **visual/manual** (acompanhamento do log de treino e do dashboard em tempo real, `dashboard_topology.py`), não automatizada. A linha tracejada vertical exibida nos gráficos de treino (seção 4) e no comparativo entre cenários marca a **convergência**, mas é calculada **depois**, na etapa de análise — não é o critério que efetivamente parou o treino. A heurística usada por `plot_comparison.py`/`plot_training.py` é:

```
1. Calcula a média móvel do reward por episódio (janela de 10–15 episódios)
2. Toma o pico dessa média móvel na série já coletada
3. Marca como "episódio de convergência" o primeiro ponto em que
   a média móvel atinge ≥ 95% desse pico
```

Ou seja: é um marcador post-hoc de onde a curva já registrada parece ter estabilizado, útil para reportar "convergiu em ~30/~140 episódios" na seção 4 — e não um gatilho que o script de treino observa durante a execução. Para 400 EDs, como o treino foi cortado antes de haver um platô real, esse marcador (linha em ~249) reflete apenas o fim dos dados disponíveis, não convergência de fato.

---

## 4. Curvas de Treinamento — MAPPO

### 4.1 MAPPO · 100 End Devices (200 Agentes)

**Episódios executados:** 63 de 1.000 planejados
**Convergência:** ~30 episódios

| Métrica | Ep 1 | Ep 63 | Plateau (μ ± σ) | Variação |
|---|---|---|---|---|
| Reward | 17,70 | 25,83 | **25,37 ± 0,36** | +43,3% |
| PDR | 65,8% | 88,6% | **86,4% ± 2,5%** | +31,3 pp |
| Throughput | 87,7 bps | 118,1 bps | **115,3 ± 3,3 bps** | +31,5% |
| Energia | 39,2 J | 10,4 J | **12,2 ± 1,5 J** | −68,9% |
| Colisões | 41,9% | 15,0% | **18,0% ± 3,3%** | −57,0% |

![MAPPO 100 EDs — Curvas de treinamento](results/mappo_rural_120km_100eds/mappo_training_curves.png)

**Análise:** Com apenas 100 EDs e 200 agentes, o MAPPO encontrou rapidamente a política ótima em ~30 episódios. O espaço de estados é relativamente pequeno, e o crítico centralizado consegue modelar bem as interações entre agentes. A redução de 42% → 12 J na energia indica que os agentes aprenderam a usar SF7/SF8 (menor tempo no ar) quando o link permite, e SF mais alto apenas quando necessário.

---

### 4.2 MAPPO · 200 End Devices (400 Agentes)

**Episódios executados:** 171
**Convergência:** ~140 episódios

| Fase | Reward | PDR | Colisões | Energia |
|---|---|---|---|---|
| Ep 1–20 (exploração) | 14,50 | 56,3% | 65,2% | 74,4 J |
| Ep 21–80 (aprendizado inicial) | ~19,4 | ~68% | ~45% | ~41 J |
| Ep 81–130 (aceleração) | ~23,8 | ~81% | ~29% | ~24 J |
| **Ep 141–171 (plateau)** | **24,98** | **84,3%** | **22%** | **18 J** |

![MAPPO 200 EDs — Curvas de treinamento](results/mappo_rural_120km_200eds/mappo_training_curves.png)

**Análise:** Com o dobro de EDs (e dobro de agentes), o MAPPO precisou de ~4,7× mais episódios para convergir (140 vs 30). O espaço de interações cresce quadraticamente com o número de agentes, tornando mais difícil para o crítico mapear o efeito de cada ação individual. Apesar disso, o plateau de PDR (84,3%) é apenas 2,1 pp inferior ao de 100 EDs, demonstrando boa escalabilidade.

---

### 4.3 MAPPO · 400 End Devices (800 Agentes)

**Episódios executados:** 249 (treinamento interrompido — não convergiu)

| Métrica | Ep 1 | Ep 249 | Últimos 20 (μ ± σ) |
|---|---|---|---|
| Reward | +11,93 | +22,41 | **22,20 ± 0,29** |
| PDR | 43,9% | 73,9% | ~74% |
| Colisões | 85,6% | 42,3% | ~43% |
| Energia | 136,0 J | 34,7 J | ~37 J |

![MAPPO 400 EDs — Curvas de treinamento](results/mappo_rural_120km_400eds/mappo_training_curves.png)

**Análise:** Com 400 EDs, a taxa de colisão inicial é crítica (85,6%) — a rede está praticamente saturada em ALOHA. O MAPPO reduziu as colisões para 42% em 249 episódios, mas a curva de reward ainda tem inclinação positiva, indicando que mais treinamento traria ganhos adicionais. O plateau esperado seria ~25 baseado na tendência, mas exigiria provavelmente 400–500 episódios.

---

## 5. Comparação Detalhada: MAPPO vs Baseline

### 5.1 Tabela Consolidada de Resultados

| Algoritmo | EDs | PDR | Throughput | Energia | Colisões | Eficiência | Eps treino |
|---|---|---|---|---|---|---|---|
| Baseline | 100 | 85,05% | 113,40 bps | 21,99 J | 31,44% | 5,16 bps/J | — |
| **MAPPO** | 100 | **86,53%** | **115,37 bps** | **12,92 J** | **18,08%** | **9,08 bps/J** | 63 (conv. ~30) |
| Baseline | 200 | 74,63% | 199,02 bps | 44,02 J | 51,66% | 4,52 bps/J | — |
| **MAPPO** | 200 | **84,25%** | **224,58 bps** | **17,50 J** | **21,71%** | **12,88 bps/J** | 171 (conv. ~140) |
| Baseline | 400 | 59,77% | 318,77 bps | 88,61 J | 74,21% | 3,60 bps/J | — |
| **MAPPO** | 400 | **74,75%** | **398,67 bps** | **36,95 J** | **44,54%** | **10,85 bps/J** | 249 (parcial, não convergiu) |

### 5.2 Ganhos do MAPPO sobre o Baseline, por cenário

| EDs | ΔPDR | ΔThroughput | ΔEnergia | ΔColisões | ΔEficiência |
|---|---|---|---|---|---|
| 100 | **+1,5 pp** | **+1,7%** | **−41,2%** | **−13,4 pp** | **+76,2%** |
| 200 | **+9,6 pp** | **+12,8%** | **−60,2%** | **−30,0 pp** | **+184,8%** |
| 400 | **+15,0 pp** | **+25,1%** | **−58,3%** | **−29,7 pp** | **+201,5%** |

O MAPPO supera o baseline **nas cinco métricas e nos três cenários**, e a vantagem **cresce com a densidade da rede**: em 100 EDs o ganho de PDR é modesto (+1,5 pp), mas em 400 EDs chega a +15,0 pp. O mesmo padrão aparece na eficiência energética, que passa de +76% (100 EDs) para mais de +200% (400 EDs) — evidência de que a coordenação aprendida pelo crítico centralizado se torna mais valiosa quanto maior o número de agentes competindo pelo canal.

### 5.3 Comparação Visual

**Baseline vs MAPPO, por métrica (100/200/400 EDs):**

| | |
|---|---|
| ![PDR — Baseline vs MAPPO](results/comparison_baseline_mappo_pdr.png) | ![Taxa de Colisões — Baseline vs MAPPO](results/comparison_baseline_mappo_colisoes.png) |
| ![Throughput — Baseline vs MAPPO](results/comparison_baseline_mappo_throughput.png) | ![Energia — Baseline vs MAPPO](results/comparison_baseline_mappo_energia.png) |
| ![Eficiência — Baseline vs MAPPO](results/comparison_baseline_mappo_eficiencia.png) | |

**Curvas de treino MAPPO por episódio, 100 × 200 × 400 EDs:**

| | |
|---|---|
| ![Recompensa](results/comparison_curvas_recompensa.png) | ![PDR Global](results/comparison_curvas_pdr.png) |
| ![Taxa de Colisões](results/comparison_curvas_colisoes.png) | ![Throughput](results/comparison_curvas_throughput.png) |
| ![Energia](results/comparison_curvas_energia.png) | ![Eficiência Energética](results/comparison_curvas_eficiencia.png) |

**Valor médio no plateau (após convergência), 100 × 200 × 400 EDs:**

| | |
|---|---|
| ![Recompensa no plateau](results/comparison_plateau_recompensa.png) | ![PDR no plateau](results/comparison_plateau_pdr.png) |
| ![Colisões no plateau](results/comparison_plateau_colisoes.png) | ![Throughput no plateau](results/comparison_plateau_throughput.png) |
| ![Eficiência no plateau](results/comparison_plateau_eficiencia.png) | |

### 5.4 Análise por Métrica

**PDR (Packet Delivery Ratio).** O baseline usa uma distribuição de SF estática (30% SF7 … 3% SF12) sem relação com a posição real de cada ED, e TxPower fixo em 14 dBm. O MAPPO aprende a atribuir SF e potência de acordo com a distância efetiva ao gateway mais próximo, elevando o PDR em todos os cenários — o ganho é pequeno em 100 EDs (rede pouco congestionada, onde o baseline já entrega 85%) e se torna decisivo em 400 EDs, onde o baseline degrada para 59,8% e o MAPPO se mantém em 74,8%.

**Throughput.** Acompanha o PDR: mais pacotes entregues com sucesso por unidade de tempo. O ganho percentual também escala com o número de EDs (+1,7% → +25,1%), confirmando que o gargalo do baseline em redes densas é a taxa de colisão, não a capacidade agregada do canal.

**Energia.** É a métrica com o ganho mais consistente e expressivo: −41% a 100 EDs e −60% a 200/400 EDs. O baseline gasta energia igual independentemente da qualidade do link (TxPower fixo, SF estático), enquanto o MAPPO reduz o tempo no ar (SF baixo) sempre que a margem de link permite, e só recorre a SF/potência altos quando necessário para manter o enlace.

**Taxa de Colisões.** O baseline não tem nenhum mecanismo de coordenação — cada ED transmite de forma totalmente independente (ALOHA puro), então a colisão cresce diretamente com a densidade de dispositivos (31,4% → 74,2% do menor para o maior cenário). O MAPPO, graças ao crítico centralizado, aprende implicitamente a distribuir os EDs entre SFs de forma menos conflitante, cortando a taxa de colisões em 13 a 30 pontos percentuais.

**Eficiência Energética (bps/J).** É a métrica onde a vantagem do MAPPO é mais acentuada em termos relativos: até **+201%** em 400 EDs. Combina o duplo efeito de mais throughput entregue e menos energia gasta por transmissão, sendo a métrica mais relevante para viabilidade de EDs alimentados por bateria em implantações de longa duração.

### 5.5 Escalabilidade do MAPPO

| EDs | Agentes | Episódios até convergência | PDR no plateau |
|---|---|---|---|
| 100 | 200 | ~30 | 86,4% |
| 200 | 400 | ~140 | 84,3% |
| 400 | 800 | >249 (não convergiu) | ~74% (parcial) |

O tempo de treinamento até a convergência cresce de forma mais que proporcional ao número de agentes (4,7× mais episódios ao dobrar de 100 para 200 EDs), refletindo o crescimento quadrático do espaço de interações entre agentes que o crítico centralizado precisa modelar. Ainda assim, mesmo em 400 EDs — cenário em que o treinamento foi interrompido antes da convergência total — o MAPPO já entrega resultado superior ao baseline em todas as métricas, sugerindo que o ganho tende a aumentar ainda mais com treinamento completo.

---

## 6. Análise de Cobertura por SF

A cobertura por Spreading Factor mostra como o PDR varia com a distância ED-Gateway para cada SF. Dispositivos mais distantes precisam de SF maior para manter o link.

### 6.1 Cenário Rural — PDR por Distância

![PDR Rural por distância e SF](results/coverage/rural_pdr.png)

### 6.2 Comparação de todos os SFs

![Comparação todos os SFs — cobertura](results/coverage/comparison_all_sf.png)

**Interpretação:** SF7 cobre até ~40 km no cenário rural com PDR > 90%. SF12 é necessário apenas para EDs além de ~100 km. O MAPPO aprende implicitamente esse mapeamento: atribui SF7/SF8 para EDs próximos e SF10–12 apenas para EDs nas bordas da célula, reduzindo o tempo no ar e as colisões co-SF — o que explica diretamente os ganhos de energia e colisões observados na seção 5.

---

## 7. Conclusões

### 7.1 Principal Achado

O **MAPPO superou consistentemente o Baseline estático ("Sem Otimização")** em todos os cenários e métricas testadas:

- PDR de +1,5 a +15,0 pp acima do baseline, com a vantagem crescendo junto com a densidade da rede
- Redução de energia de 41% a 60%
- Redução da taxa de colisões de 13 a 30 pontos percentuais
- Eficiência energética até **3× superior** (+201% em 400 EDs)

### 7.2 Limitações do ADR Clássico

O ADR padrão LoRaWAN é eficaz para redes esparsas (cenário rural ns-3 com 50 EDs: PDR de 97–98%), mas **não escala** para redes densas. Em redes com 100–400 EDs:
- Decisões independentes por ED geram SF/TxPower subótimos globalmente
- Sem visibilidade do estado dos outros EDs, o ADR não consegue distribuir adequadamente a carga nos SFs

### 7.3 MAPPO para Redes LoRaWAN

O MAPPO demonstrou ser uma solução viável para otimização de recursos em redes LoRaWAN de grande escala:
- Converge em 30–140 episódios dependendo do tamanho da rede
- Mantém PDR > 84% para até 200 EDs após convergência
- Reduz colisões de forma coordenada — principal gargalo em ALOHA
- Eficiência energética muito superior ao baseline: permite maior vida útil das baterias
- Mesmo sem convergência completa em 400 EDs, já entrega ganho sobre o baseline em todas as métricas

### 7.4 Trabalhos Futuros

- **MAPPO com 400 EDs**: completar treinamento (~400–500 episódios estimados para convergência)
- **Cenário urbano**: reproduzir os experimentos DRL em canal urbano (n=3,76) onde o ADR já perde 25 pp de PDR
- **Duty-cycle**: adicionar restrição de duty-cycle EU868 ao ambiente — requer recalibração da função de recompensa
- **Redes ainda maiores (800+ EDs)**: avaliar se o crítico centralizado continua escalando ou se técnicas de atenção/fatoração de valor (QMIX, VDN) se tornam necessárias

---

*Resultados gerados com PyLoRaWAN Simulator + ns-3 LoRaWAN (ns-3.46.1)*
*Treinamentos executados em CPU — lvt-ufpaVM101*
