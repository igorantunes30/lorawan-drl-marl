"""
Dashboard tempo real — Topologia LoRaWAN + DRL
Acesse: http://localhost:8050

  Cor do ponto  → Spreading Factor (SF7=verde … SF12=roxo)
  Tamanho       → TxPower (2 dBm=pequeno … 14 dBm=grande)
"""

import json, os, re
import numpy as np
import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.graph_objects as go
from plotly.subplots import make_subplots

STATE_FILE = "/tmp/lorawan_drl_state.json"
# Candidatos de log — usa o modificado mais recentemente
_LOG_CANDIDATES = [
    "/tmp/lorawan_masac.log",
    "/tmp/lorawan_mappo.log",
    "/tmp/lorawan_mat.log",
]

def _active_log():
    """Retorna o arquivo de log mais recentemente modificado entre os candidatos."""
    import os
    valid = [(os.path.getmtime(p), p) for p in _LOG_CANDIDATES
             if os.path.exists(p) and os.path.getsize(p) > 0]
    return max(valid)[1] if valid else _LOG_CANDIDATES[1]

SF_COLORS = {
    7:  "#00e676",
    8:  "#a5d63a",
    9:  "#ffeb3b",
    10: "#ff9800",
    11: "#f44336",
    12: "#bf5af2",
}
GW_COLORS  = ["#00bcd4", "#ff5722", "#da8fff", "#ffc107"]
# TP → tamanho visual do ponto (bem diferenciado)
TP_SIZES   = {2: 7, 5: 11, 8: 16, 11: 22, 14: 30}

# Sensibilidade do gateway (SX1301) por SF — dBm
GW_SENS = {7: -130.0, 8: -132.5, 9: -135.0, 10: -137.5, 11: -140.0, 12: -142.5}
# Parâmetros do canal — atualizados dinamicamente a partir do state JSON
PL_A = 7.7   # referência a 1m (dB) — constante
PL_B_DEFAULT = 27.5  # 10 * 2.75 (rural); urbano seria 37.6

def is_out_of_range(tp_dbm, sf, dist_m, pl_b=PL_B_DEFAULT):
    """True se o ED não consegue atingir nenhum GW com o SF/TP atual."""
    if dist_m < 1:
        return False
    rx = tp_dbm - (PL_A + pl_b * np.log10(dist_m))
    return rx < GW_SENS[sf]

DARK  = "#0d1117"
PANEL = "#161b22"
GRID  = "#21262d"
TEXT  = "#e6edf3"
MUTED = "#8b949e"

app = dash.Dash(__name__, title="LoRaWAN DRL Topology")
app.index_string = app.index_string.replace(
    "</head>",
    "<style>body{margin:0;background:#0d1117;} .js-plotly-plot .plotly .modebar{display:none}</style></head>",
)

app.layout = html.Div(
    style={"backgroundColor": DARK, "height": "100vh", "display": "flex",
           "flexDirection": "column", "fontFamily": "monospace", "color": TEXT,
           "overflow": "hidden"},
    children=[
        # ── Barra de status ───────────────────────────────────────────────
        html.Div(
            id="status-bar",
            style={"backgroundColor": PANEL, "padding": "8px 20px",
                   "borderBottom": f"1px solid {GRID}",
                   "display": "flex", "gap": "32px", "alignItems": "center",
                   "fontSize": "13px", "flexShrink": "0"},
        ),

        # ── Corpo: mapa + sidebar ─────────────────────────────────────────
        html.Div(
            style={"display": "flex", "flex": "1", "overflow": "hidden"},
            children=[
                # Mapa principal
                dcc.Graph(
                    id="topology-map",
                    style={"flex": "1", "height": "100%"},
                    config={"displayModeBar": False},
                ),
                # Sidebar
                html.Div(
                    style={"width": "240px", "backgroundColor": PANEL,
                           "borderLeft": f"1px solid {GRID}",
                           "display": "flex", "flexDirection": "column",
                           "padding": "12px 8px", "gap": "6px",
                           "overflowY": "auto", "flexShrink": "0"},
                    children=[
                        html.Div("Spreading Factor",
                                 style={"color": MUTED, "fontSize": "11px",
                                        "letterSpacing": "1px", "marginBottom": "2px"}),
                        dcc.Graph(id="sf-bar",
                                  style={"height": "200px"},
                                  config={"displayModeBar": False}),
                        html.Hr(style={"borderColor": GRID, "margin": "4px 0"}),
                        html.Div("TxPower",
                                 style={"color": MUTED, "fontSize": "11px",
                                        "letterSpacing": "1px", "marginBottom": "2px"}),
                        dcc.Graph(id="tp-bar",
                                  style={"height": "175px"},
                                  config={"displayModeBar": False}),
                        html.Hr(style={"borderColor": GRID, "margin": "4px 0"}),
                        html.Div("Legenda SF",
                                 style={"color": MUTED, "fontSize": "11px",
                                        "letterSpacing": "1px", "marginBottom": "4px"}),
                        html.Div(id="sf-legend"),
                        html.Hr(style={"borderColor": GRID, "margin": "4px 0"}),
                        html.Div("Legenda TP (tamanho)",
                                 style={"color": MUTED, "fontSize": "11px",
                                        "letterSpacing": "1px", "marginBottom": "4px"}),
                        html.Div(id="tp-legend"),
                    ],
                ),
            ],
        ),

        dcc.Interval(id="tick", interval=1000, n_intervals=0),
    ],
)


# ── helpers ───────────────────────────────────────────────────────────────────

def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return None

def last_log_line():
    try:
        pat = re.compile(
            r"Ep\s+(\d+).*reward=([+-]?\d+\.\d+).*Tput=([\d.]+)bps.*E=([\d.]+)J"
            r".*PDR=([\d.]+).*Coll=([\d.]+)%")
        last = None
        log_path = _active_log()
        with open(log_path) as f:
            for line in f:
                m = pat.search(line)
                if m:
                    last = m
        if last:
            return (int(last.group(1)), float(last.group(2)),
                    float(last.group(3)), float(last.group(4)),
                    float(last.group(5)), float(last.group(6)))
    except Exception:
        pass
    return None, None, None, None, None, None

def badge(label, value, color):
    return html.Div(
        style={"display": "flex", "flexDirection": "column", "alignItems": "center"},
        children=[
            html.Span(label, style={"color": MUTED, "fontSize": "10px"}),
            html.Span(value, style={"color": color, "fontSize": "16px",
                                    "fontWeight": "bold"}),
        ])

def sf_legend_items():
    items = []
    for sf, col in SF_COLORS.items():
        items.append(html.Div(
            style={"display": "flex", "alignItems": "center", "gap": "6px",
                   "fontSize": "12px", "marginBottom": "3px"},
            children=[
                html.Div(style={"width": "12px", "height": "12px",
                                "borderRadius": "50%", "backgroundColor": col,
                                "flexShrink": "0"}),
                html.Span(f"SF{sf}"),
            ]))
    # Entrada para fora de cobertura
    items.append(html.Div(
        style={"display": "flex", "alignItems": "center", "gap": "6px",
               "fontSize": "12px", "marginTop": "6px"},
        children=[
            html.Div(style={"width": "12px", "height": "12px",
                            "backgroundColor": "#3a3f47",
                            "border": "2px solid #ff4444",
                            "flexShrink": "0"}),
            html.Span("Fora cobertura", style={"color": "#ff4444"}),
        ]))
    return items

def tp_legend_items():
    items = []
    for tp, sz in TP_SIZES.items():
        px = max(6, sz // 2)
        items.append(html.Div(
            style={"display": "flex", "alignItems": "center", "gap": "6px",
                   "fontSize": "12px", "marginBottom": "3px"},
            children=[
                html.Div(style={"width": f"{px}px", "height": f"{px}px",
                                "borderRadius": "50%", "backgroundColor": "#58a6ff",
                                "flexShrink": "0"}),
                html.Span(f"{tp} dBm"),
            ]))
    return items


# ── callback ──────────────────────────────────────────────────────────────────

@app.callback(
    Output("topology-map", "figure"),
    Output("sf-bar",       "figure"),
    Output("tp-bar",       "figure"),
    Output("status-bar",   "children"),
    Output("sf-legend",    "children"),
    Output("tp-legend",    "children"),
    Input("tick",          "n_intervals"),
)
def update(_):
    state = load_state()
    ep_log, rew_log, tput_log, e_log, pdr_log, coll_log = last_log_line()

    base_layout = dict(
        paper_bgcolor=PANEL, plot_bgcolor=DARK,
        font=dict(color=TEXT, size=10),
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, showticklabels=False),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, showticklabels=False),
    )

    # ── aguardando dados ─────────────────────────────────────────────────────
    if state is None:
        empty = go.Figure(layout={**base_layout})
        status = [html.Span("Aguardando o treinamento iniciar…",
                            style={"color": MUTED})]
        return empty, empty, empty, status, sf_legend_items(), tp_legend_items()

    pl_b = 10.0 * state.get("path_loss_exp", 2.75)
    sfs  = state["sfs"]
    tps  = state["tps"]
    ed_x = np.array(state["ed_x"]) / 1000
    ed_y = np.array(state["ed_y"]) / 1000
    gw_x = np.array(state["gw_x"]) / 1000
    gw_y = np.array(state["gw_y"]) / 1000
    R    = state["radius"] / 1000
    n_gw = state["n_gateways"]
    ep   = state["episode"]
    step = state["step"]
    rew  = state["reward"]
    tput = state["throughput"]
    nrg  = state["total_energy"]
    eff  = tput / max(nrg, 1e-6)

    # ── MAPA PRINCIPAL ───────────────────────────────────────────────────────
    topo = go.Figure()

    # Círculo da área
    theta = np.linspace(0, 2 * np.pi, 300)
    topo.add_trace(go.Scatter(
        x=R * np.cos(theta), y=R * np.sin(theta),
        mode="lines", line=dict(color="#30363d", dash="dot", width=1),
        showlegend=False, hoverinfo="skip"))

    # Raio SF12 do gateway (alcance máximo)
    r_sf12 = 10 ** ((14 - (-142.5) - PL_A) / pl_b) / 1000
    for k in range(n_gw):
        th2 = np.linspace(0, 2 * np.pi, 200)
        topo.add_trace(go.Scatter(
            x=gw_x[k] + r_sf12 * np.cos(th2),
            y=gw_y[k] + r_sf12 * np.sin(th2),
            mode="lines",
            line=dict(color=GW_COLORS[k % 4], dash="dot", width=0.8),
            opacity=0.25, showlegend=False, hoverinfo="skip"))

    # Calcular cobertura por dispositivo
    ed_x_m = np.array(state["ed_x"])
    ed_y_m = np.array(state["ed_y"])
    gw_x_m = np.array(state["gw_x"])
    gw_y_m = np.array(state["gw_y"])
    oor = []   # índices fora de cobertura
    cov = []   # índices dentro de cobertura
    for i in range(state["n_devices"]):
        dists = np.hypot(ed_x_m[i] - gw_x_m, ed_y_m[i] - gw_y_m)
        d_min = float(np.min(dists))
        if is_out_of_range(float(tps[i]), int(sfs[i]), d_min, pl_b):
            oor.append(i)
        else:
            cov.append(i)

    n_oor = len(oor)

    # EDs dentro de cobertura — círculos agrupados por SF
    for sf_val in range(7, 13):
        idx = [i for i in cov if sfs[i] == sf_val]
        if not idx:
            continue
        xs    = [ed_x[i] for i in idx]
        ys    = [ed_y[i] for i in idx]
        sizes = [TP_SIZES.get(int(tps[i]), 10) for i in idx]
        hover = [f"ED {i}<br>SF {sfs[i]}<br>TP {tps[i]} dBm" for i in idx]
        topo.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers",
            marker=dict(
                symbol="circle",
                color=SF_COLORS[sf_val],
                size=sizes,
                line=dict(width=0.4, color=DARK),
                opacity=0.9,
            ),
            name=f"SF{sf_val}",
            text=hover,
            hovertemplate="%{text}<extra></extra>",
        ))

    # EDs fora de cobertura — quadrados cinza com borda vermelha
    if oor:
        xs_oor    = [ed_x[i] for i in oor]
        ys_oor    = [ed_y[i] for i in oor]
        sizes_oor = [TP_SIZES.get(int(tps[i]), 10) for i in oor]
        hover_oor = [f"ED {i} ⚠ FORA DE COBERTURA<br>SF {sfs[i]}<br>TP {tps[i]} dBm" for i in oor]
        topo.add_trace(go.Scatter(
            x=xs_oor, y=ys_oor, mode="markers",
            marker=dict(
                symbol="square",
                color="#3a3f47",
                size=sizes_oor,
                line=dict(width=1.5, color="#ff4444"),
                opacity=0.85,
            ),
            name=f"Fora cobertura ({n_oor})",
            text=hover_oor,
            hovertemplate="%{text}<extra></extra>",
        ))

    # Gateways
    for k in range(n_gw):
        topo.add_trace(go.Scatter(
            x=[gw_x[k]], y=[gw_y[k]], mode="markers+text",
            marker=dict(symbol="triangle-up", size=20,
                        color=GW_COLORS[k % 4],
                        line=dict(width=1.5, color="white")),
            text=[f"GW{k+1}"], textposition="top center",
            textfont=dict(color=GW_COLORS[k % 4], size=11, family="monospace"),
            name=f"GW{k+1}", showlegend=False,
            hoverinfo="skip"))

    topo.update_layout(
        paper_bgcolor=DARK, plot_bgcolor=DARK,
        font=dict(color=TEXT, size=11),
        margin=dict(l=20, r=10, t=40, b=30),
        xaxis=dict(title="X (km)", gridcolor=GRID, zerolinecolor=GRID,
                   range=[-R * 1.12, R * 1.12], scaleanchor="y",
                   tickfont=dict(size=10)),
        yaxis=dict(title="Y (km)", gridcolor=GRID, zerolinecolor=GRID,
                   range=[-R * 1.12, R * 1.12],
                   tickfont=dict(size=10)),
        title=dict(
            text=f"<b>Ep {ep}  ·  Step {step}</b>  —  {state['n_devices']} EDs  ·  {n_gw} GWs  ·  Raio {R:.0f} km",
            x=0.5, font=dict(size=13, color=TEXT)),
        legend=dict(bgcolor=DARK, bordercolor=GRID, borderwidth=1,
                    font=dict(size=11), x=0.01, y=0.99,
                    xanchor="left", yanchor="top"),
        hoverlabel=dict(bgcolor=PANEL, font_size=11),
    )

    # ── BARRA SF ─────────────────────────────────────────────────────────────
    sf_labels  = [f"SF{s}" for s in range(7, 13)]
    sf_counts  = [sfs.count(s) for s in range(7, 13)]
    sf_bar = go.Figure(go.Bar(
        x=sf_counts, y=sf_labels, orientation="h",
        marker_color=[SF_COLORS[s] for s in range(7, 13)],
        text=sf_counts, textposition="outside",
        textfont=dict(size=10),
    ))
    sf_bar.update_layout(
        paper_bgcolor=PANEL, plot_bgcolor=PANEL,
        margin=dict(l=30, r=30, t=4, b=4),
        xaxis=dict(gridcolor=GRID, range=[0, state["n_devices"] * 1.2],
                   showticklabels=False),
        yaxis=dict(gridcolor=GRID, tickfont=dict(size=11)),
        showlegend=False,
    )

    # ── BARRA TP ─────────────────────────────────────────────────────────────
    tp_vals   = [2, 5, 8, 11, 14]
    tp_counts = [tps.count(tp) for tp in tp_vals]
    tp_bar = go.Figure(go.Bar(
        x=tp_counts, y=[f"{tp}dBm" for tp in tp_vals], orientation="h",
        marker_color="#58a6ff",
        text=tp_counts, textposition="outside",
        textfont=dict(size=10),
    ))
    tp_bar.update_layout(
        paper_bgcolor=PANEL, plot_bgcolor=PANEL,
        margin=dict(l=40, r=30, t=4, b=4),
        xaxis=dict(gridcolor=GRID, range=[0, state["n_devices"] * 1.2],
                   showticklabels=False),
        yaxis=dict(gridcolor=GRID, tickfont=dict(size=11)),
        showlegend=False,
    )

    # ── STATUS BAR ───────────────────────────────────────────────────────────
    ep_disp   = ep_log   if ep_log   is not None else ep
    # Recompensa: prioriza log (acumulada por episódio), depois ep_reward do state, depois step reward
    rew_disp  = (rew_log if rew_log is not None
                 else state.get("ep_reward", rew))
    tput_disp = tput_log if tput_log is not None else tput
    e_disp    = e_log    if e_log    is not None else nrg
    pdr_disp  = pdr_log  if pdr_log  is not None else state.get("global_pdr", 0.0)
    coll_disp = coll_log if coll_log is not None else state.get("collision_rate", 0.0) * 100
    eff_disp  = tput_disp / max(e_disp, 1e-6)
    rew_color = "#2ca02c" if rew_disp >= 0 else "#d62728"

    status = [
        badge("Episódio",      str(ep_disp),               "#58a6ff"),
        badge("Step",          str(step),                   MUTED),
        badge("Recompensa",    f"{rew_disp:+.3f}",          rew_color),
        badge("Throughput",    f"{tput_disp:.1f} bps",      "#2ca02c"),
        badge("Energia",       f"{e_disp:.2f} J",           "#d62728"),
        badge("Eficiência",    f"{eff_disp:.2f} bps/J",     "#ff7f0e"),
        badge("PDR",           f"{pdr_disp:.1%}",           "#00e5ff"),
        badge("Colisões",      f"{coll_disp:.1f}%",         "#ff9800"),
        badge("SF modal",      f"SF{max(set(sfs), key=sfs.count)}", "#e040fb"),
        badge("TP médio",      f"{np.mean(tps):.1f} dBm",   "#58a6ff"),
        badge("Fora cobertura",f"{n_oor}/{state['n_devices']}","#ff4444"),
    ]

    return topo, sf_bar, tp_bar, status, sf_legend_items(), tp_legend_items()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8050)
    args = ap.parse_args()
    print(f"\n  LoRaWAN DRL Topology Dashboard  →  http://localhost:{args.port}\n")
    app.run(debug=False, host="0.0.0.0", port=args.port)
