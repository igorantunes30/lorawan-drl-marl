# Parâmetros de Configuração da Simulação

Documentação de todos os parâmetros configurados para a simulação do **PyLoRaWAN Simulator**.
Fonte: [`parametors.py`](parametors.py). Override via YAML/JSON suportado por [`config_loader.py`](config_loader.py).

---

## Rede

| Parâmetro | Valor | Unidade | Descrição |
|---|---|---|---|
| `num_devices` | 50 | — | Número de end devices LoRa |
| `num_gateways` | 1 | — | Número de gateways |
| `area_size` | 10000 | m | Dimensão da área (10 km × 10 km) |

## Mobilidade

| Parâmetro | Valor | Unidade | Descrição |
|---|---|---|---|
| `lambda_rate` | 0.1 | Hz | Taxa de movimentação (~10 s entre movimentos) |
| `speed` | 1.5 | m/s | Velocidade do device |
| `mobility_enabled` | `True` | — | Mobilidade ativada |
| `model` | `random_walk` | — | Modelo de mobilidade (`gauss_markov`, `levy_walk`, `random_walk`, `matrix`) |

## LoRa PHY

| Parâmetro | Valor | Unidade | Descrição |
|---|---|---|---|
| `sf_range` | `[7, 8, 9, 10, 11, 12]` | — | Spreading Factors |
| `tx_power` | 14 | dBm | Potência TX inicial (máx EU868) |
| `frequency_mhz` | `[868.1, 868.3, 868.5]` | MHz | Canais EU868 default |
| `ht_m` | 1.5 | m | Altura do device |
| `hr_m` | 30 | m | Altura do gateway |
| `bw` | `[125000]` | Hz | Largura de banda (125k/250k/500k) |
| `cr` | 1 | — | Coding Rate (1=4/5, 2=4/6, 3=4/7, 4=4/8) |
| `pl` | 20 | bytes | Payload (compatível FLoRa/ns-3) |

## Simulação

| Parâmetro | Valor | Unidade | Descrição |
|---|---|---|---|
| `simulation_time` | 3600 | s | Duração (1 hora) |
| `adr_enabled` | `True` | — | Adaptive Data Rate ativado |
| `model_pathloss` | `log_normal_shadowing` | — | Modelo de propagação default |
| `random_seed` | 42 | — | Seed de reprodutibilidade (`None` = aleatório) |

**Modelos de pathloss válidos:** `okumura_hata`, `log_distance`, `fspl`, `cost_hata`, `log_normal_shadowing`, `correlated_shadowing`, `building_penetration`, `fading`, `oulu`

## Ruído

| Parâmetro | Valor | Unidade | Descrição |
|---|---|---|---|
| `k` | 1.38e-23 | J/K | Constante de Boltzmann |
| `temperatura` | 294.15 | K | Temperatura de referência (~21 °C) |
| `noise_figure` | 6 | dB | Fator de ruído (SX1272 típico) |

## Duty Cycle

| Parâmetro | Valor | Descrição |
|---|---|---|
| `ed_dc_limit_percent` | 1 % | ED uplink |
| `gw_rx1_dc_limit_percent` | 1 % | GW RX1 downlink |
| `gw_rx2_dc_limit_percent` | 10 % | GW RX2 downlink |

## Janelas de Recepção

| Parâmetro | Valor | Unidade | Descrição |
|---|---|---|---|
| `receive_delay1` | 1 | s | Delay antes da janela RX1 |
| `receive_delay2` | 2 | s | Delay antes da janela RX2 |
| `rd1` | 1 | s | Dormência antes da recepção |
| `rd2` | 1 | s | Dormência depois da recepção |
| `trx1` | 1 | s | Duração da janela RX1 |
| `trx2` | 2 | s | Duração da janela RX2 |

## Energia

| Parâmetro | Valor | Unidade | Descrição |
|---|---|---|---|
| `voltage` | 3.3 | V | Tensão de alimentação |
| `rx_current_ma` | 11.2 | mA | Corrente RX (SX1272) |
| `rx_delay_current_ma` | 1.4 | mA | Corrente em RX delay / standby |
| `sleep_current_ma` | 0.0015 | mA | Corrente sleep (SX1272) |

**Corrente TX por potência (`tx_current_table`, mA — RN2483):**

| Potência (dBm) | 14 | 12 | 10 | 8 | 6 | 4 | 2 |
|---|---|---|---|---|---|---|---|
| Corrente (mA) | 38 | 35.1 | 32.4 | 30 | 27.5 | 24.7 | 22.3 |

## Ganho de Antena

| Parâmetro | Valor | Unidade | Descrição |
|---|---|---|---|
| `gw_antenna_gain` | 3 | dBi | Antena gateway (omnidirecional) |
| `ed_antenna_gain` | 0 | dBi | Antena end device (chip antenna) |

## Interferência

`interference_model` = `semtech` (Semtech AN1200.18) ou `goursaud` (ns-3 default, mais conservador).

Matriz 6×6 — limiar de razão energia_sinal/energia_interferente (dB) para sobreviver.
Linhas/Colunas: SF12, SF11, SF10, SF9, SF8, SF7.

**`interference_matrix` (Semtech, default):**

| alvo\interf | SF12 | SF11 | SF10 | SF9 | SF8 | SF7 |
|---|---|---|---|---|---|---|
| SF12 | 1 | -23 | -24 | -25 | -25 | -25 |
| SF11 | -20 | 1 | -20 | -21 | -22 | -22 |
| SF10 | -18 | -17 | 1 | -17 | -18 | -19 |
| SF9 | -15 | -14 | -13 | 1 | -13 | -15 |
| SF8 | -13 | -13 | -12 | -11 | 1 | -11 |
| SF7 | -9 | -9 | -9 | -9 | -8 | 1 |

**`interference_matrix_goursaud` (ns-3, co-SF threshold 6 dB):**

| alvo\interf | SF12 | SF11 | SF10 | SF9 | SF8 | SF7 |
|---|---|---|---|---|---|---|
| SF12 | 6 | -36 | -36 | -36 | -36 | -36 |
| SF11 | -29 | 6 | -33 | -33 | -33 | -33 |
| SF10 | -28 | -26 | 6 | -30 | -30 | -30 |
| SF9 | -27 | -25 | -23 | 6 | -27 | -27 |
| SF8 | -24 | -22 | -20 | -19 | 6 | -24 |
| SF7 | -20 | -16 | -18 | -19 | -16 | 6 |

## SNR Mínimo por SF (dB)

LoRa Design Guide / ns-3 / FLoRa.

| SF | 12 | 11 | 10 | 9 | 8 | 7 |
|---|---|---|---|---|---|---|
| SNR mín (dB) | -20 | -17.5 | -15 | -12.5 | -10 | -7.5 |

## Sensibilidade do Device por SF (dBm)

`sensitivity_table` — SX1272 / ns-3 / FLoRa.

| SF \ BW | 125 kHz | 250 kHz | 500 kHz |
|---|---|---|---|
| 7 | -124.0 | -121.0 | -118.0 |
| 8 | -127.0 | -124.0 | -121.0 |
| 9 | -130.0 | -127.0 | -124.0 |
| 10 | -133.0 | -130.0 | -127.0 |
| 11 | -135.5 | -132.5 | -129.5 |
| 12 | -137.0 | -134.0 | -131.0 |

## Sensibilidade do Gateway por SF (dBm)

`gw_sensitivity_table` — SX1301 (~6 dB melhor que SX1272), ref. ns-3 LoRaWAN.

| SF \ BW | 125 kHz | 250 kHz | 500 kHz |
|---|---|---|---|
| 7 | -130.0 | -127.0 | -124.0 |
| 8 | -132.5 | -129.5 | -126.5 |
| 9 | -135.0 | -132.0 | -129.0 |
| 10 | -137.5 | -134.5 | -131.5 |
| 11 | -140.0 | -137.0 | -134.0 |
| 12 | -142.5 | -139.0 | -136.0 |

## ADR

| Parâmetro | Valor | Unidade | Descrição |
|---|---|---|---|
| `ADR_HISTORY_SIZE` | 20 | — | Tamanho do histórico de SNR |
| `ADR_SNR_MARGIN_DB` | 10 | dB | Margem de segurança |
| `ADR_STEP_DB` | 3 | dB | Tamanho do passo ADR |

## LR-FHSS

| Parâmetro | Valor | Descrição |
|---|---|---|
| `lrfhss_ratio` | 0.0 | Fração de devices usando LR-FHSS (0.0=off, 0.5=metade) |
| `lrfhss_code_rate` | `1/3` | Code rate (`1/3`, `2/3`, `1/2`) |
| `lrfhss_obw` | 35 | Occupied Bandwidth (nº de canais de hopping) |
| `lrfhss_num_headers` | 3 | Nº de headers por pacote |
| `lrfhss_acrda_window` | 3 | Janela ACRDA (múltiplos do período de transmissão) |

---

# Gráficos usados no artigo

Os resultados do artigo (Seção *Experimental Setup*, subseção *Results: Urban vs Rural, ADR off vs ADR on, Mobile vs Static*) usam **6 figuras**, todas salvas em `plots/global/*.png` e copiadas para `IEEE ACCESS/fig/results/`.

## Pipeline comum

1. **Geração de dados.** Os scripts `run_*` executam o simulador para cada configuração e gravam três arquivos por cenário em `simulador/`:
   - `results_{scn}{suffix}_summary.json` — métricas agregadas (PDR, colisões, energia total…);
   - `results_{scn}{suffix}_packets.csv` — uma linha por transmissão (inclui retransmissões): `snr`, `sinr`, `rssi`, `airtime`, `is_retx`, `device_id`…;
   - `results_{scn}{suffix}_devices.csv` — uma linha por dispositivo: `device_id`, `energy_mj`.
   - `suffix` codifica mobilidade + ADR: `""` (mobile/off), `_adr` (mobile/on), `_static` (static/off), `_static_adr` (static/on).
2. **8 séries por figura** = 2 cenários (`urban`, `rural`) × 2 ADR (`off`, `on`) × 2 mobilidades (`mobile`, `static`).
3. **Plotagem.** Cada script de plot lê os arquivos acima e grava o `.png` em `plots/global/` (matplotlib, backend `Agg`, `dpi=160`).
4. **Codificação visual** (consistente nas 6 figuras):
   - **cor = cenário × ADR**: urban/off azul `#1f77b4`, urban/on roxo `#9467bd`, rural/off verde `#2ca02c`, rural/on cinza `#7f7f7f`;
   - **mobilidade**: barras/boxplots → opacidade (`mobile` α=1.0, `static` α=0.5); curvas CDF → estilo de linha (`mobile` sólida, `static` tracejada).

## Como regenerar

```bash
cd simulador
# 1) gerar dados das 8 configurações (urban/rural × adr × static)
python run_all_configs.py          # ou run_compare_urban_rural*.py / run_static_compare.py
# 2) gerar as figuras do artigo
python plots/plot_global_compare.py     # pdr.png, collision_rate.png (, snr_distribution.png)
python plots/plot_distributions.py      # hist_retx.png, cdf_energy.png, box_radio.png
python plots/cdf_throughput_per_tx.py   # cdf_throughput_per_tx.png
# 3) copiar plots/global/*.png -> ../fig/results/
```

## Figuras

| Figura no artigo | Arquivo | Script · função | Tipo | O que mostra / como é calculado |
|---|---|---|---|---|
| `fig:res_pdr` | `pdr.png` | `plot_global_compare.py` · `plot_pdr` | Barras agrupadas | PDR global por cenário. Valor lido direto de `summary.json` → `results.pdr_percent`. |
| `fig:res_collision_rate` | `collision_rate.png` | `plot_global_compare.py` · `plot_collision_rate` | Barras agrupadas | Taxa de colisão (%) = `100 × channel_stats.total_collisions / total_packets` do `summary.json`. |
| `fig:res_retx` | `hist_retx.png` | `plot_distributions.py` · `plot_retx_hist` | Barras agrupadas | Total de retransmissões por cenário. Conta linhas com `is_retx=true` no `packets.csv`, agrupadas por `device_id` e somadas. |
| `fig:res_energy` | `cdf_energy.png` | `plot_distributions.py` · `plot_energy_cdf` | CDF (8 curvas) | Distribuição da energia consumida por dispositivo. `energy_mj/1000` (J) do `devices.csv`, ordenado, CDF empírica `y = i/n`. |
| `fig:res_tput` | `cdf_throughput_per_tx.png` | `cdf_throughput_per_tx.py` · `main` | CDF (8 curvas) | Vazão por transmissão = `payload_bits / airtime` por pacote (payload = 20 B = 160 bits; `airtime` do `packets.csv`). Reflete a taxa efetiva no ar (função de SF/BW/CR); ADR levando a SF7 aumenta a vazão. |
| `fig:res_box_radio` | `box_radio.png` | `plot_distributions.py` · `plot_radio_box` | 3 boxplots (RSSI/SNR/SINR) | Métricas de rádio por pacote. Colunas `rssi` (dBm), `snr` (dB), `sinr` (dB) do `packets.csv`; um boxplot por série (`showfliers=False`, mediana preta). |

**Observação:** `snr_distribution.png` (CDF + boxplot de SNR) também é gerado por `plot_global_compare.py`, mas **não** é usado no artigo. A figura de arquitetura `fig/infraLoRa.jpeg` (Introdução) é um diagrama, não gerado por estes scripts.