# Análise de Resultados: Controle de Recursos LoRaWAN com DRL Multi-Agente

> **Cenário:** Rede LoRaWAN rural · 4 Gateways · Raio 120 km · Canal Log-Distance (n=2,75, σ=8 dB) · ALOHA (sem duty-cycle)
>
> **Variáveis de controle por agente:** Spreading Factor (SF7–SF12) e Potência de Transmissão (TxPower)

---

## Sumário

1. [Configuração Experimental](#1-configuração-experimental)
2. [Baselines](#2-baselines)
3. [Algoritmos DRL](#3-algoritmos-drl)
4. [Curvas de Treinamento — MAPPO](#4-curvas-de-treinamento--mappo)
5. [Curvas de Treinamento — MASAC](#5-curvas-de-treinamento--masac)
6. [Comparação entre Algoritmos](#6-comparação-entre-algoritmos)
7. [Análise de Cobertura por SF](#7-análise-de-cobertura-por-sf)
8. [Conclusões](#8-conclusões)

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
| Sem Otimização | 100 | 85,1% | 113,4 bps | 22,0 J | 31,4% | 5,16 bps/J |
| Sem Otimização | 200 | 74,6% | 199,0 bps | 44,0 J | 51,7% | 4,52 bps/J |
| Sem Otimização | 400 | 59,8% | 318,8 bps | 88,6 J | 74,2% | 3,60 bps/J |

> **Observação:** O ADR clássico (ns-3, simlora1–4) foi avaliado separadamente em cenários urbano e rural com 50 EDs — resultados na seção de análise de cobertura. Nos experimentos de escalonamento (100/200/400 EDs), o baseline "Sem Otimização" serve como referência para os algoritmos DRL.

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

## 3. Algoritmos DRL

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

Em redes ALOHA, colisões são determinadas pelo **comportamento coletivo** — se dois EDs escolhem o mesmo canal/SF ao mesmo tempo, ambos perdem. O crítico centralizado captura essa interdependência global, permitindo que os atores individuais aprendam políticas que minimizem colisões de forma coordenada. O update on-policy garante que a política aprendida seja sempre consistente com o comportamento atual.

---

### 3.2 MASAC — Multi-Agent Soft Actor-Critic

**Tipo:** Off-policy · Replay buffer · Entropia máxima

**Princípio de funcionamento:**

O MASAC estende o SAC ao cenário multi-agente. A principal diferença em relação ao MAPPO é o uso de um **replay buffer** de experiências passadas e o objetivo de **máxima entropia**:

```
J(π) = E [ Σ_t  r_t + α · H(π(·|s_t)) ]
```

O parâmetro de temperatura α é ajustado **automaticamente** (auto-tuning) para manter a entropia no nível desejado, garantindo exploração suficiente mesmo em estágios avançados do treinamento.

**Hiperparâmetros (configuração Run 3 / 100 EDs):**

| Parâmetro | Valor |
|---|---|
| Steps por episódio (n_steps) | 30 |
| Updates por step | 5 |
| Replay buffer size | 5.000 |
| Batch size | 256 |
| Soft update τ | 0,005 |
| Learning rate | 3×10⁻⁴ |
| Temperatura α | auto-tuning |

**Por que o MASAC tem menor desempenho neste cenário?**

O replay buffer armazena transições de **políticas anteriores** (off-policy). Em redes ALOHA densas, o padrão de colisões muda drasticamente à medida que a política evolui — experiências antigas tornam-se não-representativas do estado atual da rede. Com buffer de apenas 5.000 transições e 800 agentes, o buffer esgota rapidamente e a diversidade de experiências é limitada. O MAPPO, ao usar rollouts completos do passo atual, sempre treina com dados consistentes com a política vigente.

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

## 5. Curvas de Treinamento — MASAC

### 5.1 MASAC · 100 End Devices (200 Agentes)

**Episódios executados:** 67  
**Convergência:** ~40 episódios

| Métrica | Ep 1 | Plateau | MAPPO 100 EDs | Diferença |
|---|---|---|---|---|
| Reward/passo | 0,6155 | **0,5679** | 0,8457 | −32,9% |
| PDR | 70,8% | **67,9%** | 86,4% | −18,5 pp |
| Colisões | 46,6% | **48,8%** | 18,0% | +30,8 pp |
| Eficiência | — | **2,24 bps/J** | 9,05 bps/J | −75,2% |

![MASAC 100 EDs — Curvas de treinamento](results/masac_rural_120km_100eds/masac_training_curves.png)

**Análise:** O MASAC com 100 EDs convergiu rapidamente (~40 ep) mas em nível inferior ao MAPPO. Curiosamente, o reward no plateau (0,5679) é **menor** que no episódio 1 (0,6155), indicando que o algoritmo ficou preso em um mínimo local. A alta taxa de colisões (49%) sugere que os agentes não conseguiram coordenar o acesso ao canal — padrão esperado para um algoritmo off-policy com buffer pequeno.

---

### 5.2 MASAC · 200 End Devices (400 Agentes) — 3 Runs

Foram realizadas 3 configurações distintas para o MASAC com 200 EDs:

| Run | n_steps | updates/step | lr | buffer | batch | learning_starts | Eps | PDR plateau |
|---|---|---|---|---|---|---|---|---|
| 1 | 30 | 5 | 3×10⁻⁴ | 5.000 | 256 | — | 54 | ~46% |
| 2 | 30 | 2 | 1×10⁻⁴ | 15.000 | 128 | 300 | 72 | ~49% |
| **3** | **60** | **4** | **1×10⁻⁴** | **15.000** | **128** | **300** | **62** | **~51%** |

| Métrica | Ep 1 | Plateau (Run 3) | MAPPO 200 EDs |
|---|---|---|---|
| Reward/passo | — | **0,34** | 0,83 |
| PDR | 56,7% | **51%** | 84,3% |
| Colisões | 68,0% | **74,4%** | 22% |
| Eficiência | — | **1,53 bps/J** | 11,7 bps/J |

![MASAC 200 EDs — Curvas de treinamento](results/masac_rural_120km_200eds/masac_training_curves.png)

**Análise:** Nenhuma das 3 configurações conseguiu se aproximar do MAPPO. Com 200 EDs e buffer de 15.000 transições, apenas 25% do buffer foi preenchido (3.720/15.000) ao final dos experimentos — a diversidade de experiências é insuficiente para generalização. O `learning_starts=300` (Run 2 e 3) foi introduzido para garantir um buffer mínimo antes de iniciar as atualizações, mas não resolveu o problema central de escala.

---

### 5.3 MASAC · 400 End Devices (800 Agentes)

**Episódios executados:** 153 (interrompido — ainda em fase inicial)

| Métrica | Ep 1 | Ep 153 | Últimos 10 (μ ± σ) |
|---|---|---|---|
| Reward | +7,03 | +10,20 | **9,18 ± 0,72** |
| PDR | 28,6% | 37,1% | ~35% |
| Colisões | 95,0% | 88,8% | ~90% |

![MASAC 400 EDs — Curvas de treinamento](results/masac_rural_120km_400eds/masac_training_curves.png)

**Análise:** Com 400 EDs, o MASAC parte de condições ainda piores que o MAPPO (PDR=28,6% vs 43,9% no Ep1) devido à política inicial aleatória com temperatura α alta — o SAC favorece máxima exploração no início, o que resulta em transmissões caóticas. Com 800 agentes, o replay buffer de 5.000 transições (6,25 transições/agente) é severamente insuficiente para aprendizado significativo.

---

## 6. Comparação entre Algoritmos

### 6.1 Tabela Consolidada de Resultados

| Algoritmo | EDs | PDR | Throughput | Energia | Colisões | Eficiência | Eps treino |
|---|---|---|---|---|---|---|---|
| **Baseline** | 100 | 85,1% | 113,4 bps | 22,0 J | 31,4% | 5,16 bps/J | — |
| **Baseline** | 200 | 74,6% | 199,0 bps | 44,0 J | 51,7% | 4,52 bps/J | — |
| **Baseline** | 400 | 59,8% | 318,8 bps | 88,6 J | 74,2% | 3,60 bps/J | — |
| **MAPPO** | 100 | **86,5%** | **115,4 bps** | **12,9 J** | **18,1%** | **9,08 bps/J** | 63 (conv. ~30) |
| **MAPPO** | 200 | **84,3%** | **224,6 bps** | **17,5 J** | **21,7%** | **12,9 bps/J** | 171 (conv. ~140) |
| **MAPPO** | 400 | **74,8%** | **398,7 bps** | **36,9 J** | **44,5%** | **10,8 bps/J** | 249 (parcial) |
| MASAC | 100 | 68,3% | 91,1 bps | 40,9 J | 48,3% | 2,25 bps/J | 67 |
| MASAC | 200 | 54,9% | 146,3 bps | 82,0 J | 71,0% | 1,80 bps/J | 75 |
| MASAC | 400 | 37,3% | 198,7 bps | 163,9 J | 89,6% | 1,22 bps/J | 153 |

### 6.2 Ganhos do MAPPO sobre o Baseline

| EDs | ΔPDR | ΔThroughput | ΔEnergia | ΔEficiência |
|---|---|---|---|---|
| 100 | +1,4 pp | +1,8% | **−41,4%** | **+76,0%** |
| 200 | +9,7 pp | +12,9% | **−60,2%** | **+185,2%** |
| 400 | +15,0 pp | +25,1% | **−58,3%** | **+200,3%** |

O MAPPO supera o baseline em todos os cenários. O ganho de eficiência energética é especialmente expressivo — até **3× melhor** com 200 e 400 EDs — pois o MAPPO aprende a usar SF baixo (SF7/SF8) quando o link permite, reduzindo drasticamente o tempo no ar.

### 6.3 Comparação Visual

![Comparação Baseline vs MAPPO vs MASAC](results/comparison_baseline_mappo_masac.png)

![Comparação 100 vs 200 vs 400 EDs](results/comparison_100_200_400eds.png)

### 6.4 Escalabilidade: Episódios para Convergir

| EDs | MAPPO | MASAC | Razão MASAC/MAPPO |
|---|---|---|---|
| 100 | ~30 eps | ~40 eps | 1,3× |
| 200 | ~140 eps | >75 eps* | — |
| 400 | >249 eps* | >153 eps* | — |

*não convergiu no total de episódios executados

O MAPPO escala melhor: com 100 EDs converge em 30 episódios, com 200 EDs em 140 (4,7× mais), mas ainda assim atinge um plateau de PDR comparável (−2,1 pp). O MASAC, mesmo após múltiplas tentativas de tuning, não conseguiu reproduzir o desempenho do MAPPO em nenhum cenário.

### 6.5 Por que o MAPPO supera o MASAC neste cenário?

| Fator | MAPPO (vantagem) | MASAC (limitação) |
|---|---|---|
| **Consistência de dados** | On-policy: traina sempre com rollouts da política atual | Off-policy: buffer mistura políticas antigas e novas |
| **Coordenação** | Crítico centralizado vê estado global a cada atualização | Crítico centralizado, mas com dados estocásticos do buffer |
| **Densidade de rede** | Coordenação por rollout completo minimiza colisões | Experiências antigas refletem padrão de colisões desatualizado |
| **Escala** | 800 agentes com rollout de 30 steps = 24.000 amostras/update | 800 agentes com buffer 5.000 = 6,25 amostras/agente |
| **Exploração** | ε-greedy suave via entropia PPO | α alto no início → política caótica → colisões massivas |

---

## 7. Análise de Cobertura por SF

A cobertura por Spreading Factor mostra como o PDR varia com a distância ED-Gateway para cada SF. Dispositivos mais distantes precisam de SF maior para manter o link.

### 7.1 Cenário Rural — PDR por Distância

![PDR Rural por distância e SF](results/coverage/rural_pdr.png)

### 7.2 Comparação de todos os SFs

![Comparação todos os SFs — cobertura](results/coverage/comparison_all_sf.png)

**Interpretação:** SF7 cobre até ~40 km no cenário rural com PDR > 90%. SF12 é necessário apenas para EDs além de ~100 km. O MAPPO aprende implicitamente esse mapeamento: atribui SF7/SF8 para EDs próximos e SF10–12 apenas para EDs nas bordas da célula, reduzindo o tempo no ar e as colisões co-SF.

---

## 8. Conclusões

### 8.1 Principal Achado

O **MAPPO superou consistentemente o Baseline e o MASAC** em todos os cenários testados:

- **vs Baseline:** Redução de até 60% na energia, aumento de até 200% na eficiência energética, redução de 30–57% nas colisões
- **vs MASAC:** PDR até 2,0× superior, eficiência energética até 8,9× superior

### 8.2 Limitações do ADR Clássico

O ADR padrão LoRaWAN é eficaz para redes esparsas (cenário rural ns-3 com 50 EDs: PDR de 97–98%), mas **não escala** para redes densas. Em redes com 100–400 EDs:
- Decisões independentes por ED geram SF/TxPower subótimos globalmente
- Sem visibilidade do estado dos outros EDs, o ADR não consegue distribuir adequadamente a carga nos SFs

### 8.3 MAPPO para Redes LoRaWAN

O MAPPO demonstrou ser uma solução viável para otimização de recursos em redes LoRaWAN de grande escala:
- Converge em 30–140 episódios dependendo do tamanho da rede
- Mantém PDR > 84% para até 200 EDs após convergência
- Reduz colisões de forma coordenada — principal gargalo em ALOHA
- Eficiência energética muito superior ao baseline: permite maior vida útil das baterias

### 8.4 Trabalhos Futuros

- **MAPPO com 400 EDs**: completar treinamento (~400–500 episódios estimados para convergência)
- **MASAC com buffer maior**: 50.000–100.000 transições + `learning_starts` proporcional
- **Cenário urbano**: reprovar os experimentos DRL em canal urbano (n=3,76) onde o ADR já perde 25 pp de PDR
- **Duty-cycle**: adicionar restrição de duty-cycle EU868 ao ambiente — requer recalibração da função de recompensa

---

*Resultados gerados com PyLoRaWAN Simulator + ns-3 LoRaWAN (ns-3.46.1)*  
*Treinamentos executados em CPU — lvt-ufpaVM101*
