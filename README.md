# Análise de Resultados: Controle de Recursos LoRaWAN com DRL Multi-Agente

> **Cenário:** Rede LoRaWAN rural · 4 Gateways · Raio 120 km · Canal Log-Distance (n=2,75, σ=8 dB) · ALOHA (sem duty-cycle)
>
> **Variáveis de controle por agente:** Spreading Factor (SF7–SF12) e Potência de Transmissão (TxPower)

---

## Sumário

1. [Configuração Experimental](#1-configuração-experimental)
2. [Baselines](#2-baselines)
3. [Algoritmo DRL — MASAC](#3-algoritmo-drl--masac)
4. [Curvas de Treinamento — MASAC](#4-curvas-de-treinamento--masac)
5. [Comparação com o Baseline](#5-comparação-com-o-baseline)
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
| Sem Otimização | 100 | 85,1% | 113,4 bps | 22,0 J | 31,4% | 5,16 bps/J |
| Sem Otimização | 200 | 74,6% | 199,0 bps | 44,0 J | 51,7% | 4,52 bps/J |
| Sem Otimização | 400 | 59,8% | 318,8 bps | 88,6 J | 74,2% | 3,60 bps/J |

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

## 3. Algoritmo DRL — MASAC

### 3.1 MASAC — Multi-Agent Soft Actor-Critic

**Tipo:** Off-policy · Replay buffer · Entropia máxima

**Princípio de funcionamento:**

O MASAC estende o SAC ao cenário multi-agente. Cada agente mantém um **replay buffer** de experiências passadas e otimiza o objetivo de **máxima entropia**:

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

**Desafios do MASAC neste cenário:**

O replay buffer armazena transições de **políticas anteriores** (off-policy). Em redes ALOHA densas, o padrão de colisões muda drasticamente à medida que a política evolui — experiências antigas tornam-se não-representativas do estado atual da rede. Com buffer de apenas 5.000 transições e até 800 agentes simultâneos (400 EDs), o buffer esgota rapidamente e a diversidade de experiências é limitada, dificultando a convergência para uma política coordenada de acesso ao canal.

---

## 4. Curvas de Treinamento — MASAC

### 4.1 MASAC · 100 End Devices (200 Agentes)

**Episódios executados:** 67
**Convergência:** ~40 episódios

| Métrica | Ep 1 | Plateau |
|---|---|---|
| Reward/passo | 0,6155 | **0,5679** |
| PDR | 70,8% | **67,9%** |
| Colisões | 46,6% | **48,8%** |
| Eficiência | — | **2,24 bps/J** |

![MASAC 100 EDs — Curvas de treinamento](results/masac_rural_120km_100eds/masac_training_curves.png)

**Análise:** O MASAC com 100 EDs convergiu rapidamente (~40 ep), mas o reward no plateau (0,5679) é **menor** que no episódio 1 (0,6155), indicando que o algoritmo ficou preso em um mínimo local. A alta taxa de colisões (49%) sugere que os agentes não conseguiram coordenar o acesso ao canal — padrão esperado para um algoritmo off-policy com buffer pequeno frente a um espaço de 200 agentes.

---

### 4.2 MASAC · 200 End Devices (400 Agentes) — 3 Runs

Foram realizadas 3 configurações distintas para o MASAC com 200 EDs:

| Run | n_steps | updates/step | lr | buffer | batch | learning_starts | Eps | PDR plateau |
|---|---|---|---|---|---|---|---|---|
| 1 | 30 | 5 | 3×10⁻⁴ | 5.000 | 256 | — | 54 | ~46% |
| 2 | 30 | 2 | 1×10⁻⁴ | 15.000 | 128 | 300 | 72 | ~49% |
| **3** | **60** | **4** | **1×10⁻⁴** | **15.000** | **128** | **300** | **62** | **~51%** |

| Métrica | Ep 1 | Plateau (Run 3) |
|---|---|---|
| Reward/passo | — | **0,34** |
| PDR | 56,7% | **51%** |
| Colisões | 68,0% | **74,4%** |
| Eficiência | — | **1,53 bps/J** |

![MASAC 200 EDs — Curvas de treinamento](results/masac_rural_120km_200eds/masac_training_curves.png)

**Análise:** Nenhuma das 3 configurações produziu uma política satisfatória. Com 200 EDs e buffer de 15.000 transições, apenas 25% do buffer foi preenchido (3.720/15.000) ao final dos experimentos — a diversidade de experiências é insuficiente para generalização. O `learning_starts=300` (Run 2 e 3) foi introduzido para garantir um buffer mínimo antes de iniciar as atualizações, mas não resolveu o problema central de escala.

---

### 4.3 MASAC · 400 End Devices (800 Agentes)

**Episódios executados:** 153 (interrompido — ainda em fase inicial)

| Métrica | Ep 1 | Ep 153 | Últimos 10 (μ ± σ) |
|---|---|---|---|
| Reward | +7,03 | +10,20 | **9,18 ± 0,72** |
| PDR | 28,6% | 37,1% | ~35% |
| Colisões | 95,0% | 88,8% | ~90% |

![MASAC 400 EDs — Curvas de treinamento](results/masac_rural_120km_400eds/masac_training_curves.png)

**Análise:** Com 400 EDs, a política inicial aleatória com temperatura α alta faz o SAC favorecer máxima exploração no início, o que resulta em transmissões caóticas (PDR inicial de apenas 28,6%). Com 800 agentes, o replay buffer de 5.000 transições (6,25 transições/agente) é severamente insuficiente para aprendizado significativo, e o treinamento foi interrompido ainda em fase de melhoria (reward com inclinação positiva, sem plateau claro).

---

## 5. Comparação com o Baseline

### 5.1 Tabela Consolidada de Resultados

| Algoritmo | EDs | PDR | Throughput | Energia | Colisões | Eficiência | Eps treino |
|---|---|---|---|---|---|---|---|
| **Baseline** | 100 | **85,1%** | **113,4 bps** | **22,0 J** | **31,4%** | **5,16 bps/J** | — |
| **Baseline** | 200 | **74,6%** | 199,0 bps | **44,0 J** | **51,7%** | **4,52 bps/J** | — |
| **Baseline** | 400 | **59,8%** | 318,8 bps | **88,6 J** | **74,2%** | **3,60 bps/J** | — |
| MASAC | 100 | 68,3% | 91,1 bps | 40,9 J | 48,3% | 2,25 bps/J | 67 |
| MASAC | 200 | 54,9% | 146,3 bps | 82,0 J | 71,0% | 1,80 bps/J | 75 |
| MASAC | 400 | 37,3% | 198,7 bps | 163,9 J | 89,6% | 1,22 bps/J | 153 |

### 5.2 MASAC vs. Baseline

| EDs | ΔPDR | ΔThroughput | ΔEnergia | ΔEficiência |
|---|---|---|---|---|
| 100 | −16,8 pp | −19,7% | **+85,9%** | **−56,4%** |
| 200 | −19,7 pp | −26,5% | **+86,4%** | **−60,2%** |
| 400 | −22,5 pp | −37,7% | **+85,0%** | **−66,1%** |

Nos três cenários avaliados, o MASAC **não superou** o baseline estático: PDR, throughput e eficiência energética ficaram consistentemente abaixo, e o consumo de energia foi cerca de 85% maior. Esse resultado é consistente com o diagnóstico da seção 3.1 e 4 — o replay buffer relativamente pequeno frente ao número de agentes (200–800) impede que o algoritmo aprenda uma política de acesso ao canal coordenada antes do fim do treinamento disponível.

### 5.3 Comparação Visual

![Comparação Baseline vs MASAC](results/comparison_baseline_masac.png)

### 5.4 Convergência do MASAC por Escala

| EDs | Agentes | Episódios executados | Convergência observada |
|---|---|---|---|
| 100 | 200 | 67 | ~40 eps (em mínimo local) |
| 200 | 400 | até 75 (Run 3: 62) | sem convergência estável |
| 400 | 800 | 153 | não convergiu (treino interrompido) |

O tempo necessário para sequer estabilizar a política cresce com o número de agentes, enquanto a capacidade do replay buffer permanece fixa (5.000–15.000 transições) — a razão transições/agente cai de ~25 (100 EDs) para ~6,25 (400 EDs), o que ajuda a explicar a degradação progressiva do PDR e do reward nos cenários maiores.

---

## 6. Análise de Cobertura por SF

A cobertura por Spreading Factor mostra como o PDR varia com a distância ED-Gateway para cada SF. Dispositivos mais distantes precisam de SF maior para manter o link.

### 6.1 Cenário Rural — PDR por Distância

![PDR Rural por distância e SF](results/coverage/rural_pdr.png)

### 6.2 Comparação de todos os SFs

![Comparação todos os SFs — cobertura](results/coverage/comparison_all_sf.png)

**Interpretação:** SF7 cobre até ~40 km no cenário rural com PDR > 90%. SF12 é necessário apenas para EDs além de ~100 km. Idealmente, um agente de RL bem treinado aprenderia esse mapeamento — atribuindo SF7/SF8 a EDs próximos e SF10–12 apenas aos EDs nas bordas da célula. Os resultados da seção 4 indicam que o MASAC, nas configurações testadas, não convergiu de forma estável para essa política, especialmente em redes mais densas (200–400 EDs).

---

## 7. Conclusões

### 7.1 Principal Achado

Nos cenários testados, o **MASAC não superou o baseline estático** ("Sem Otimização"):

- PDR de 16,8 a 22,5 pp inferior ao baseline, degradando com o aumento do número de EDs
- Consumo de energia ~85% maior que o baseline em todos os cenários
- Eficiência energética 56–66% inferior à do baseline

### 7.2 Limitações do ADR Clássico

O ADR padrão LoRaWAN é eficaz para redes esparsas (cenário rural ns-3 com 50 EDs: PDR de 97–98%), mas **não escala** para redes densas. Em redes com 100–400 EDs:
- Decisões independentes por ED geram SF/TxPower subótimos globalmente
- Sem visibilidade do estado dos outros EDs, o ADR não consegue distribuir adequadamente a carga nos SFs

### 7.3 MASAC para Redes LoRaWAN — Diagnóstico

Nas configurações testadas, o MASAC não se mostrou uma solução pronta para otimização de recursos em redes LoRaWAN de médio/grande porte:
- Convergiu rapidamente em cenários pequenos (100 EDs, ~40 episódios), mas para uma política inferior ao baseline
- Não atingiu plateau estável em 200 e 400 EDs dentro do orçamento de treinamento disponível
- A causa mais provável é a razão desfavorável entre tamanho do replay buffer (5.000–15.000 transições) e número de agentes (200–800), que limita a diversidade de experiências disponíveis para cada atualização

### 7.4 Trabalhos Futuros

- **MASAC com buffer maior**: 50.000–100.000 transições + `learning_starts` proporcional ao número de agentes
- **MASAC com mais episódios de treino**: especialmente para 200 e 400 EDs, onde não houve convergência
- **Cenário urbano**: reproduzir os experimentos DRL em canal urbano (n=3,76) onde o ADR já perde 25 pp de PDR
- **Duty-cycle**: adicionar restrição de duty-cycle EU868 ao ambiente — requer recalibração da função de recompensa

---

*Resultados gerados com PyLoRaWAN Simulator + ns-3 LoRaWAN (ns-3.46.1)*
*Treinamentos executados em CPU — lvt-ufpaVM101*
