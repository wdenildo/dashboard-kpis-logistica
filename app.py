"""
Painel de Indicadores Logísticos
Dados simulados gerados por código (seed 2025) para demonstração.
Os cálculos estatísticos ficam em calculos.py (funções puras, testáveis).
Autor: Wdenildo Júnior
"""

import warnings
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats
from scipy.signal import savgol_filter

from calculos import (
    LIE_OTIF,
    SEMENTE,
    TETO_OTIF,
    ajustar_modelo,
    detectar_anomalias_mad,
    faixa_otif,
    formatar_ptbr,
    gerar_otif,
    grafico_controle,
    pontos_anotados,
    ppk_inferior,
    previsao_otif,
)
from rotulos import (
    FONTE_ANOMALIA,
    FONTE_REGIAO,
    LADO_REGIAO,
    deslocamento_rotulo,
    deslocamentos_anomalias,
    diametro_bolha,
    quebrar_rotulo,
    raio_bolha,
)

warnings.filterwarnings("ignore")

AVISO_SIMULADO = (
    "Dados simulados: os números deste painel são gerados por código para "
    "demonstração e não representam nenhuma empresa."
)

# ─────────────────────────────────────────────────────────────────
#  CONFIG DA PÁGINA
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Painel de Indicadores Logísticos",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────
#  CSS GLOBAL: mobile-first, tema escuro refinado
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;700;800&display=swap');

/* ── Reset & base ── */
html, body, [class*="css"] {
    font-family: 'JetBrains Mono', monospace !important;
}
.stApp {
    background: #070B0F;
    color: #E2EAF0;
}
.block-container {
    padding: 0.5rem 1rem 2rem 1rem !important;
    max-width: 100% !important;
}

/* ── Esconder elementos padrão Streamlit ── */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

/* ── Header customizado ── */
.app-header {
    background: #0E1318;
    border-bottom: 1px solid #1E2D3D;
    padding: 14px 20px;
    margin: -0.5rem -1rem 1.2rem -1rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
}
.app-logo {
    font-size: 1.3rem;
    font-weight: 900;
    color: #00D4C8;
    letter-spacing: -0.5px;
}
.app-subtitle {
    font-size: 0.65rem;
    color: #94A3B8;
    letter-spacing: 2px;
}
.app-timestamp {
    font-size: 0.7rem;
    color: #00D4C8;
}

/* ── Status bar ── */
.status-bar {
    background: #141B24;
    border: 1px solid #1E2D3D;
    border-radius: 6px;
    padding: 8px 14px;
    margin-bottom: 1rem;
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 0.65rem;
    color: #94A3B8;
    letter-spacing: 0.8px;
}
.status-ok   { color: #22C55E; }
.status-warn { color: #F59E0B; }
.status-err  { color: #EF4444; }

/* ── KPI Cards ── */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 10px;
    margin-bottom: 1.2rem;
}
.kpi-card {
    background: #0E1318;
    border: 1px solid #1E2D3D;
    border-radius: 8px;
    padding: 14px 16px 16px;
    position: relative;
    overflow: hidden;
}
.kpi-label {
    font-size: 0.6rem;
    color: #94A3B8;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.kpi-value {
    font-size: 1.6rem;
    font-weight: 800;
    line-height: 1;
}
.kpi-unit  { font-size: 0.75rem; color: #94A3B8; margin-left: 3px; }
.kpi-delta { font-size: 0.65rem; margin-top: 5px; }
.kpi-sub   { font-size: 0.58rem; color: #94A3B8; margin-top: 4px; font-style: italic; }
.kpi-bar   {
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 2px;
    border-radius: 0 0 8px 8px;
}

/* ── Section header ── */
.section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 1.4rem 0 0.8rem;
}
.section-accent { width: 3px; height: 18px; border-radius: 2px; flex-shrink: 0; }
.section-title  { font-size: 0.68rem; font-weight: 700; color: #E2EAF0; letter-spacing: 1.8px; }
.section-sub    { font-size: 0.6rem; color: #94A3B8; margin-top: 2px; }

/* ── Panel ── */
.panel {
    background: #0E1318;
    border: 1px solid #1E2D3D;
    border-radius: 8px;
    padding: 18px;
    margin-bottom: 12px;
}

/* ── Tabela de risco ── */
.risk-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.65rem;
    margin-top: 10px;
}
.risk-table th {
    color: #94A3B8;
    text-align: left;
    padding: 5px 8px;
    border-bottom: 1px solid #1E2D3D;
    font-weight: 500;
    letter-spacing: 0.5px;
}
.risk-table td {
    padding: 6px 8px;
    border-bottom: 1px solid #0E1318;
    color: #E2EAF0;
}
.risk-table tr:hover td { background: #141B24; }
.panel-title {
    font-size: 0.78rem;
    font-weight: 700;
    color: #E2EAF0;
    letter-spacing: 1.8px;
    margin-bottom: 6px;
}

/* ── Etiqueta de estatística ao lado do título do gráfico ── */
.stat-tag {
    background: #141B24;
    border: 1px solid #1E2D3D;
    border-radius: 4px;
    color: #94A3B8;
    font-size: 0.72rem;
    padding: 1px 6px;
    margin-left: 4px;
    white-space: nowrap;
}

/* ── Aviso de dados simulados ── */
.app-notice {
    background: #141B24;
    border: 1px solid #F59E0B;
    border-left: 4px solid #F59E0B;
    border-radius: 6px;
    padding: 10px 14px;
    margin-bottom: 1rem;
    font-size: 0.72rem;
    color: #E2EAF0;
    letter-spacing: 0.4px;
}

/* ── Rodapé ── */
.app-footer {
    border-top: 1px solid #1E2D3D;
    padding: 12px 0 4px;
    font-size: 0.58rem;
    color: #94A3B8;
    letter-spacing: 0.8px;
    text-align: center;
    margin-top: 1rem;
}

/* ── Plotly responsivo ── */
.js-plotly-plot { border-radius: 6px; }

/* ── Heatmap: no celular a célula tem cerca de 20 px, então o número volta a 8 px ── */
@media (max-width: 640px) {
    .js-plotly-plot .heatmaplayer text { font-size: 8px !important; }
}

/* ── Mobile tweaks ── */
@media (max-width: 640px) {
    .block-container { padding: 0.3rem 0.6rem 2rem !important; }
    .app-header { padding: 10px 14px; }
    .kpi-grid { grid-template-columns: repeat(2, 1fr); gap: 8px; }
    .kpi-value { font-size: 1.3rem; }
    .app-logo { font-size: 1.1rem; }
    .status-bar { gap: 8px; font-size: 0.6rem; }
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
#  DADOS & CÁLCULOS (cacheados)
# ─────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def build_data() -> dict[str, Any]:
    # Um único gerador com semente fixa: a mesma sequência de np.random.seed(2025).
    rng = np.random.RandomState(SEMENTE)
    datas = pd.date_range(end=pd.Timestamp.today(), periods=90, freq="D")

    # OTIF com tendência + padrão semanal + quedas simuladas (ver calculos.gerar_otif)
    otif, anomaly_map = gerar_otif(rng)
    N = len(otif)
    anomaly_idx = sorted(anomaly_map)

    pedidos   = (450 + 30 * np.sin(2 * np.pi * np.arange(N) / 30)
                 + rng.randint(-40, 40, N)).astype(int)
    entregues = (pedidos * (otif / 100)).astype(int)
    atrasados = pedidos - entregues
    devolvidos= np.maximum(0, rng.randint(2,18,N) + (atrasados * 0.08).astype(int))

    TRANSP = ["Transportadora A", "Transportadora B", "Transportadora C", "Própria"]
    lead_times = {
        "Transportadora A": rng.normal(2.1, 0.4, N),
        "Transportadora B": rng.normal(1.8, 0.3, N),
        "Transportadora C": rng.normal(2.6, 0.7, N),
        "Própria":          rng.normal(1.2, 0.2, N),
    }

    semanas = pd.date_range(end=pd.Timestamp.today(), periods=52, freq="W")
    custo_frete = 41.5 + rng.normal(0, 1.8, 52) + np.linspace(0, 3.2, 52)
    ocupacao    = np.clip(87 + rng.normal(0, 2.5, 52), 75, 98)

    LINHAS = ["Linha A", "Linha B", "Linha C", "Linha D", "Linha E"]
    LINHAS_MIN = {"Linha A":3000,"Linha B":2000,"Linha C":4000,"Linha D":1500,"Linha E":2000}
    LINHAS_MAX = {"Linha A":15000,"Linha B":10000,"Linha C":20000,"Linha D":7000,"Linha E":9000}
    estoques = {
        "Linha A":   np.clip(rng.normal(8500,800,N)+np.linspace(0,1200,N),3000,15000),
        "Linha B":   np.clip(rng.normal(5200,600,N)-np.linspace(0,800,N),2000,10000),
        "Linha C":   np.clip(rng.normal(11000,1200,N)+np.sin(np.arange(N)/10)*1500,4000,20000),
        "Linha D":   np.clip(rng.normal(3200,500,N),1500,7000),
        "Linha E":   np.clip(rng.normal(4800,700,N)+np.linspace(0,600,N),2000,9000),
    }

    TURNOS = ["A (06-14h)", "B (14-22h)", "C (22-06h)"]
    prod_turnos = {
        "A (06-14h)": np.clip(rng.normal(26000,2200,N),18000,34000),
        "B (14-22h)": np.clip(rng.normal(24500,2500,N),16000,32000),
        "C (22-06h)": np.clip(rng.normal(22000,2800,N),14000,30000),
    }

    # Gráfico de controle de valores individuais: limites pela amplitude móvel dos
    # resíduos do modelo tendência + dia da semana (linha central varia no tempo).
    carta = grafico_controle(otif, datas)
    anomalies_bool = detectar_anomalias_mad(otif)
    anotacoes = pontos_anotados(anomalies_bool, anomaly_map)

    # Previsão 14d (ilustrativa): mesmo modelo, com faixa de previsão de 95%
    prev = previsao_otif(otif, datas)
    trend_coef = ajustar_modelo(otif, datas).inclinacao

    # Ppk inferior: só existe limite inferior de especificação (LIE = 90%)
    mu_o    = float(np.mean(otif))
    sigma_o = float(np.std(otif, ddof=1))
    ppk_inf = ppk_inferior(otif, LIE_OTIF)

    # Score de ruptura
    def ruptura(serie: np.ndarray, mn: float, mx: float) -> tuple[float, float, int]:
        atual = serie[-1]
        zona  = (atual-mn)/(mx-mn)*100
        tend  = np.polyfit(range(14), serie[-14:], 1)[0]
        days  = int((atual-mn)/max(-tend,0.01)) if tend<0 else 999
        return round(zona,1), round(tend,1), min(days,999)

    ruptura_scores = {l: ruptura(estoques[l], LINHAS_MIN[l], LINHAS_MAX[l]) for l in LINHAS}
    ruptura_critica = sum(1 for l in LINHAS if ruptura_scores[l][0] < 30)

    # Correlação
    lead_med = np.mean([lead_times[t] for t in TRANSP], axis=0)
    corr_r, corr_p = stats.pearsonr(lead_med, otif)

    # Pareto
    causas = {"Transportadora":38,"Ruptura Estoque":24,"Erro Separação":16,
              "Divergência NF":11,"Problema Embalagem":7,"Outros":4}
    sorted_c = sorted(causas.items(), key=lambda x:-x[1])
    p_labels = [x[0] for x in sorted_c]
    p_vals   = [x[1] for x in sorted_c]
    p_cum    = np.cumsum(p_vals)/sum(p_vals)*100

    # CV móvel
    roll_mean = pd.Series(otif).rolling(7).mean()
    roll_std  = pd.Series(otif).rolling(7).std()
    cv_movel  = (roll_std / roll_mean * 100).values

    return {
        "N": N, "datas": datas, "otif": otif, "anomalies_bool": anomalies_bool,
        "anomaly_idx": anomaly_idx, "anomaly_map": anomaly_map,
        "pedidos": pedidos, "atrasados": atrasados, "devolvidos": devolvidos,
        "lead_times": lead_times, "TRANSP": TRANSP,
        "custo_frete": custo_frete, "ocupacao": ocupacao, "semanas": semanas,
        "estoques": estoques, "LINHAS": LINHAS, "LINHAS_MIN": LINHAS_MIN, "LINHAS_MAX": LINHAS_MAX,
        "prod_turnos": prod_turnos, "TURNOS": TURNOS,
        "central": carta.central, "lsc": carta.lsc, "lic": carta.lic,
        "sigma_res": carta.sigma, "anotacoes": anotacoes,
        "anomaly_count": int(np.sum(anomalies_bool)),
        "fc": prev.prevista, "fc_inf": prev.inferior, "fc_sup": prev.superior,
        "datas_fc": prev.datas, "trend_coef": trend_coef,
        "otif_smooth": savgol_filter(otif,7,2),
        "ppk_inf": ppk_inf, "mu_o": mu_o, "sigma_o": sigma_o,
        "ruptura_scores": ruptura_scores, "ruptura_critica": ruptura_critica,
        "corr_r": corr_r, "corr_p": corr_p,
        "p_labels": p_labels, "p_vals": p_vals, "p_cum": p_cum,
        "cv_movel": cv_movel,
    }

d = build_data()

# ─────────────────────────────────────────────────────────────────
#  TEMA PLOTLY
# ─────────────────────────────────────────────────────────────────
BG     = "rgba(0,0,0,0)"
SURF   = "#141B24"
BORDER = "#1E2D3D"
TEAL   = "#00D4C8"
TEAL2  = "#007A74"
AMBER  = "#F59E0B"
RED    = "#EF4444"
GREEN  = "#22C55E"
BLUE   = "#3B82F6"
PURPLE = "#A855F7"
TEXT   = "#E2EAF0"
TEXTO_ESCURO = "#070B0F"
# Texto secundário: contraste >= 4,5:1 sobre #070B0F (7,7:1), #0E1318 (7,3:1) e #141B24 (6,8:1)
SUB    = "#94A3B8"
FONT   = "JetBrains Mono, monospace"
TICK   = {"size": 10, "color": SUB}
ANOT   = {"size": 10, "color": SUB}   # annotation_font de hlines/vlines

BASE = {
    "paper_bgcolor": BG, "plot_bgcolor": BG,
    "font": {"family": FONT, "color": SUB, "size": 10},
    "margin": {"l": 4, "r": 4, "t": 20, "b": 30},
    "xaxis": {"gridcolor": BORDER, "linecolor": BORDER, "zeroline": False, "tickfont": TICK,
              "title": {"font": {"color": SUB}}},
    "yaxis": {"gridcolor": BORDER, "linecolor": BORDER, "zeroline": False, "tickfont": TICK,
              "title": {"font": {"color": SUB}}},
    "legend": {"bgcolor": BG, "font": {"size": 11, "color": SUB}, "orientation": "h",
               "yanchor": "bottom", "y": 1.02},
    "hoverlabel": {"bgcolor": SURF, "bordercolor": BORDER, "font": {"family": FONT, "size": 11, "color": TEXT}},
    # Números no padrão pt-BR: vírgula decimal e ponto de milhar (eixos e hover)
    "separators": ",.",
}

br = formatar_ptbr

COR_FAIXA = {"ok": GREEN, "atencao": AMBER, "critico": RED}

def pconfig(title: str = "") -> dict[str, bool]:
    return {"displayModeBar": False, "responsive": True}

# ─────────────────────────────────────────────────────────────────
#  HELPERS HTML
# ─────────────────────────────────────────────────────────────────
def section(title: str, sub: str = "", color: str = TEAL) -> Any:
    html = f"""
    <div class="section-header">
        <div class="section-accent" style="background:{color}"></div>
        <div>
            <div class="section-title">{title}</div>
            {'<div class="section-sub">'+sub+'</div>' if sub else ''}
        </div>
    </div>"""
    # Linha em branco encerra o bloco HTML no Markdown; sem subtítulo ela sobraria.
    html = "\n".join(linha for linha in html.splitlines() if linha.strip())
    return st.markdown(html, unsafe_allow_html=True)

def kpi(
    label: str,
    value: str,
    unit: str = "",
    delta: float | None = None,
    delta_txt: str = "",
    color: str = TEAL,
    alert: bool = False,
    sub: str = "",
) -> str:
    bc     = RED if alert else color
    d_html = ""
    if delta is not None:
        dc = GREEN if delta >= 0 else RED
        ar = "▲" if delta >= 0 else "▼"
        d_html = f'<div class="kpi-delta" style="color:{dc}">{ar} {br(abs(delta), 1)}{"%" if "%" in unit else ""} {delta_txt}</div>'
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div>
            <span class="kpi-value" style="color:{bc}">{value}</span>
            <span class="kpi-unit">{unit}</span>
        </div>
        {d_html}{sub_html}
        <div class="kpi-bar" style="background:linear-gradient(90deg,{bc},transparent)"></div>
    </div>"""

# ─────────────────────────────────────────────────────────────────
#  FIGURAS
# ─────────────────────────────────────────────────────────────────
def fig_spc() -> go.Figure:
    ds = [x.strftime("%d/%m") for x in d["datas"]]
    fig = go.Figure()
    # Limites de valores individuais: ±3σ (amplitude móvel dos resíduos) em torno da
    # linha central ajustada; LSC limitado a 100%.
    fig.add_trace(go.Scatter(x=ds, y=d["lsc"], mode="lines",
        line={"color": RED,"width": 1,"dash": "dash"}, legendgroup="limites",
        name="Lim. ±3σ",
        hovertemplate="%{x}<br>LSC: %{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=ds, y=d["lic"], mode="lines",
        line={"color": RED,"width": 1,"dash": "dash"}, legendgroup="limites",
        name="LIC", showlegend=False,
        fill="tonexty", fillcolor="rgba(239,68,68,0.05)",
        hovertemplate="%{x}<br>LIC: %{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=ds, y=d["central"], mode="lines",
        line={"color": BLUE,"width": 1,"dash": "dot"},
        name="Central",
        hovertemplate="%{x}<br>Central: %{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=ds, y=[95.0]*d["N"], mode="lines",
        line={"color": GREEN,"width": 1.5,"dash": "dot"}, name="Meta 95%",
        hovertemplate="%{x}<br>Meta: %{y:.1f}%<extra></extra>"))
    # Suavização SG
    fig.add_trace(go.Scatter(x=ds, y=d["otif_smooth"], mode="lines",
        line={"color": TEAL2,"width": 1}, name="Tend. SG",
        hovertemplate="%{x}<br>Tend. SG: %{y:.1f}%<extra></extra>"))
    # Série observada
    cores = [RED if a else TEAL for a in d["anomalies_bool"]]
    sizes = [8 if a else 4 for a in d["anomalies_bool"]]
    fig.add_trace(go.Scatter(x=ds, y=d["otif"], mode="lines+markers",
        line={"color": TEAL,"width": 1.5},
        marker={"size": sizes, "color": cores, "line": {"color": "#070B0F","width": 1}},
        name="OTIF",
        hovertemplate="<b>%{x}</b><br>OTIF: %{y:.1f}%<extra></extra>"))
    # Anotações: só pontos que a detecção por MAD acusou. Vermelho = anomalia
    # (#EF4444 sobre #141B24 dá cerca de 4,6:1). As etiquetas alternam abaixo e
    # acima do ponto, com seta vertical, e rótulos longos vão em duas linhas:
    # assim nenhuma caixa alcança a coluna do ponto vizinho e nenhuma seta
    # atravessa outra etiqueta, nem no celular (ver rotulos.py e os testes).
    indices = [i for i, _ in d["anotacoes"]]
    deslocamentos = deslocamentos_anomalias(indices, d["N"])
    for (i, rotulo), (ax, ay) in zip(d["anotacoes"], deslocamentos, strict=True):
        fig.add_annotation(x=ds[i], y=d["otif"][i],
            text=quebrar_rotulo(rotulo[:26]), hovertext=rotulo, showarrow=True, arrowhead=2,
            arrowcolor=RED, font={"size": FONTE_ANOMALIA,"color": RED},
            bgcolor=SURF, bordercolor=RED, borderwidth=1, ax=ax, ay=ay)
    # Previsão (ilustrativa) com faixa de previsão de 95%, ligada ao último ponto.
    # A faixa fica no mesmo grupo de legenda da linha prevista ("Prev. 14d"):
    # um item a menos na legenda, e clicar nele liga/desliga as duas.
    ds_fc = [x.strftime("%d/%m") for x in d["datas_fc"]]
    fig.add_trace(go.Scatter(x=ds_fc + ds_fc[::-1],
        y=np.concatenate([d["fc_sup"], d["fc_inf"][::-1]]),
        fill="toself", fillcolor="rgba(245,158,11,0.12)", line={"width": 0},
        mode="lines", name="Faixa 95%", hoverinfo="skip",
        legendgroup="previsao", showlegend=False))
    fig.add_trace(go.Scatter(x=[ds[-1], *ds_fc], y=[d["otif"][-1], *d["fc"]],
        mode="lines+markers", legendgroup="previsao",
        line={"color": AMBER,"width": 1.5,"dash": "dash"},
        marker={"size": [0] + [4]*len(ds_fc),"color": AMBER}, name="Prev. 14d",
        customdata=[[d["otif"][-1]]*2] + [[lo, hi] for lo, hi in zip(d["fc_inf"], d["fc_sup"], strict=True)],
        hovertemplate="%{x}<br>Previsto: %{y:.1f}%<br>95%: %{customdata[0]:.1f} a %{customdata[1]:.1f}%<extra></extra>"))
    # Folga embaixo para as etiquetas colocadas abaixo dos pontos de anomalia.
    piso_y = min(75.0, float(np.floor(min(d["otif"].min(), d["lic"].min(), d["fc_inf"].min()) - 5)))
    fig.update_layout(**BASE, height=320)
    # Legenda com 6 itens em colunas de 31% da largura: 3 por linha, 2 linhas,
    # também no celular (390 px, área de cerca de 330 px: cada coluna tem ~100 px
    # e o maior item, símbolo de 40 px + 9 caracteres em fonte 9, ocupa ~89 px).
    # Com 7 itens em colunas de 24% o 4º item não cabia e sobrava uma 3ª linha.
    # Cor #94A3B8 sobre #070B0F: contraste de 7,7:1.
    fig.update_layout(legend={"font": {"size": 9, "color": SUB},
                              "entrywidth": 0.31, "entrywidthmode": "fraction"})
    fig.update_xaxes(nticks=15, tickangle=-45)
    fig.update_yaxes(range=[piso_y, TETO_OTIF + 1], ticksuffix="%")
    return fig

def fig_cv() -> go.Figure:
    ds = [x.strftime("%d/%m") for x in d["datas"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ds, y=d["cv_movel"], mode="lines",
        fill="tozeroy", fillcolor="rgba(0,212,200,0.07)",
        line={"color": TEAL,"width": 1.5}, name="CV 7d",
        hovertemplate="%{x}<br>CV: %{y:.2f}%<extra></extra>"))
    fig.add_hline(y=2.0, line_dash="dash", line_color=AMBER, line_width=1,
        annotation_text="Limite 2%", annotation_font=ANOT)
    fig.update_layout(**BASE, height=180)
    fig.update_xaxes(nticks=12, tickangle=-45)
    fig.update_yaxes(ticksuffix="%")
    return fig

def fig_pareto() -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    cores = [TEAL if i<3 else TEAL2 for i in range(len(d["p_labels"]))]
    fig.add_trace(go.Bar(x=d["p_labels"], y=d["p_vals"], name="Freq.",
        marker_color=cores, marker_line_color=BORDER, marker_line_width=1,
        hovertemplate="%{x}<br>%{y} ocorrências<extra></extra>"), secondary_y=False)
    fig.add_trace(go.Scatter(x=d["p_labels"], y=d["p_cum"], mode="lines+markers",
        name="% Acum.", line={"color": AMBER,"width": 2},
        marker={"size": 6,"color": AMBER},
        hovertemplate="%{x}<br>Acum: %{y:.1f}%<extra></extra>"), secondary_y=True)
    # Linha e rótulo de 80% presos ao eixo direito (percentual acumulado).
    # A anotação automática do hline usa o eixo esquerdo, por isso o rótulo é
    # uma anotação própria com yref no eixo direito.
    fig.add_hline(y=80, line_dash="dot", line_color=RED, line_width=1, secondary_y=True)
    # Dentro da área do gráfico, à direita e logo acima da linha, abaixo do último
    # ponto acumulado. À direita, fora da área, o rótulo encostaria nas marcas do
    # eixo direito no celular; à esquerda, cobriria o topo da primeira barra.
    fig.add_annotation(x=1, xref="x domain", xanchor="right", xshift=-4,
        y=80, yref="y2", yanchor="bottom", yshift=3, text="80%", showarrow=False,
        font={"size": 10, "color": TEXT}, bgcolor="rgba(7,11,15,0.75)")
    layout = {**BASE}
    layout.pop("xaxis", None); layout.pop("yaxis", None)
    fig.update_layout(**layout, height=240)
    fig.update_yaxes(secondary_y=False, gridcolor=BORDER, tickfont=TICK)
    fig.update_yaxes(secondary_y=True, range=[0, 105], tickmode="linear", tick0=0, dtick=20,
                     ticksuffix="%", tickfont=TICK)
    fig.update_xaxes(tickfont=TICK, gridcolor=BORDER)
    return fig

def fig_boxplot() -> go.Figure:
    cores = [TEAL, BLUE, AMBER, PURPLE]
    fig = go.Figure()
    for i, t in enumerate(d["TRANSP"]):
        r, g, b_ = int(cores[i][1:3],16), int(cores[i][3:5],16), int(cores[i][5:7],16)
        fig.add_trace(go.Box(y=d["lead_times"][t], name=t,
            marker_color=cores[i], line_color=cores[i],
            fillcolor=f"rgba({r},{g},{b_},0.15)",
            boxpoints="outliers", jitter=0.3,
            hovertemplate=f"{t}<br>%{{y:.2f}} d<extra></extra>",
            # Caixa, mediana e hastes: texto em português no lugar do padrão em inglês
            hoverlabel={"namelength": 0}))
    # O resumo da caixa (mediana, quartis, hastes) ignora hovertemplate no Plotly;
    # hoveron="points" mostra só os pontos, e o restante fica na leitura visual.
    fig.update_traces(hoveron="points")
    fig.update_layout(**BASE, height=240)
    fig.update_yaxes(title_text="Dias", tickfont=TICK)
    return fig

def fig_estoque() -> go.Figure:
    ds = [x.strftime("%d/%m") for x in d["datas"]]
    cores_l = [TEAL, BLUE, AMBER, GREEN, PURPLE]
    fig = go.Figure()
    for i, linha in enumerate(d["LINHAS"]):
        fig.add_trace(go.Scatter(x=ds, y=d["estoques"][linha], mode="lines",
            name=linha, line={"color": cores_l[i],"width": 2},
            hovertemplate=f"{linha}<br>%{{x}}: %{{y:,.0f}} un<extra></extra>"))
        fig.add_hline(y=d["LINHAS_MIN"][linha], line_dash="dot",
            line_color=cores_l[i], line_width=0.5, opacity=0.4)
    fig.update_layout(**BASE, height=260)
    fig.update_xaxes(nticks=12, tickangle=-45)
    # Sem tickformat fixo: o separador de milhar vem de layout.separators (",.")
    fig.update_yaxes(exponentformat="none")
    return fig

def fig_heatmap() -> go.Figure:
    sem_labels = [f"S{i+1}" for i in range(13)]
    z = []
    for turno in d["TURNOS"]:
        row = []
        for s in range(13):
            sl = slice(s*7, min(s*7+7, d["N"]))
            row.append(round(np.mean(d["prod_turnos"][turno][sl]) / 25000 * 100, 1))
        z.append(row)
    # Texto da célula sem o símbolo % e com fonte menor: no celular cada célula
    # tem cerca de 20 px e "105%" não cabia. A unidade fica no subtítulo,
    # na escala de cores e no hover.
    text = [[f"{v:.0f}" for v in row] for row in z]
    # Texto quase preto: sobre as cores da escala (vermelho, âmbar, verde, entre
    # 70% e 115%) o contraste fica acima de 5:1; o padrão do Plotly era cinza escuro.
    fig = go.Figure(go.Heatmap(
        z=z, x=sem_labels, y=d["TURNOS"], text=text, texttemplate="%{text}",
        colorscale=[[0,RED],[0.5,AMBER],[1,GREEN]], zmin=70, zmax=115,
        colorbar={"ticksuffix": "%", "tickfont": TICK, "len": 0.9, "thickness": 10},
        textfont={"size": 11, "color": TEXTO_ESCURO},
        hovertemplate="Turno %{y}<br>%{x}: %{z:.1f}% meta<extra></extra>"))
    fig.update_layout(**BASE, height=180)
    return fig

def fig_scatter_corr() -> tuple[go.Figure, float]:
    c24 = d["custo_frete"][-24:]; o24 = d["ocupacao"][-24:]
    corr, _ = stats.pearsonr(o24, c24)
    m, b = np.polyfit(o24, c24, 1)
    xl = np.linspace(o24.min(), o24.max(), 50)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=o24, y=c24, mode="markers",
        marker={"size": 7,"color": TEAL,"opacity": 0.8,"line": {"color": TEAL2,"width": 1}},
        hovertemplate="Ocup: %{x:.1f}%<br>Custo: R$%{y:.2f}<extra></extra>", name="Semanas"))
    fig.add_trace(go.Scatter(x=xl, y=m*xl+b, mode="lines",
        line={"color": AMBER,"width": 1.5,"dash": "dash"}, name=f"r={br(corr)}",
        hovertemplate="Ajuste<br>Ocup: %{x:.1f}%<br>Custo: R$%{y:.2f}<extra></extra>"))
    fig.update_layout(**BASE, height=220)
    fig.update_xaxes(ticksuffix="%", title_text="Ocup. Veículo")
    fig.update_yaxes(tickprefix="R$", title_text="Custo/ton")
    return fig, float(corr)

def fig_hist_otif() -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=d["otif"], nbinsx=20, name="OTIF",
        marker_color=TEAL, opacity=0.6,
        hovertemplate="OTIF: %{x:.1f}%<br>Freq: %{y}<extra></extra>"))
    kde_x = np.linspace(d["otif"].min()-1, d["otif"].max()+1, 200)
    kde   = stats.gaussian_kde(d["otif"])
    scale = len(d["otif"]) * (d["otif"].max()-d["otif"].min()) / 20
    fig.add_trace(go.Scatter(x=kde_x, y=kde(kde_x)*scale, mode="lines",
        line={"color": AMBER,"width": 2}, name="KDE",
        hovertemplate="KDE<br>OTIF: %{x:.1f}%<extra></extra>"))
    # Meta (95%) fica à direita da sua linha e no topo; a média (abaixo de 95%)
    # fica à esquerda da sua linha e um pouco mais abaixo: crescem em sentidos
    # opostos e em alturas diferentes, sem sobreposição no celular.
    # (Cada chamada recebe um dict novo: o Plotly altera o dict de anotação.)
    fig.add_vline(x=95, line_dash="dash", line_color=GREEN, line_width=1.5,
        annotation_text="Meta", annotation_font=ANOT,
        annotation_position="top right", annotation={"bgcolor": SURF})
    fig.add_vline(x=d["mu_o"], line_dash="dot", line_color=BLUE, line_width=1.5,
        annotation_text=f"μ={br(d['mu_o'], 1)}%", annotation_font=ANOT,
        annotation_position="top left", annotation={"bgcolor": SURF, "yshift": -18})
    fig.update_layout(**BASE, height=220)
    fig.update_xaxes(ticksuffix="%")
    return fig

def fig_bubble_regiao() -> go.Figure:
    regioes  = ["Nordeste","Norte","Sudeste","Centro-Oeste","Sul"]
    ns_r     = [96.2, 93.8, 91.5, 94.0, 88.7]
    prazo_r  = [1.8, 3.2, 4.5, 3.9, 6.1]
    vol_r    = [18400, 6200, 9800, 3100, 1500]
    cores_r  = [TEAL, BLUE, AMBER, GREEN, PURPLE]
    fig = go.Figure(go.Scatter(
        x=ns_r, y=prazo_r, mode="markers", name="Regiões",
        marker={"size": [diametro_bolha(v) for v in vol_r], "color": cores_r, "opacity": 0.7,
                    "line": {"color": BORDER,"width": 2}},
        text=regioes,
        hovertemplate="<b>%{text}</b><br>NS: %{x:.1f}%<br>Prazo: %{y:.1f}d<extra></extra>"))
    # Nomes como anotações com deslocamento fixo em pixels a partir do centro de
    # cada bolha (xshift/yshift), encostados na borda dela e no lado definido em
    # rotulos.LADO_REGIAO. Em pixels, a distância até a bolha não muda com a
    # largura da tela; os testes simulam desktop e celular. Como cada nome fica
    # colado à sua bolha, não é preciso seta.
    for nome, ns, prazo, vol in zip(regioes, ns_r, prazo_r, vol_r, strict=True):
        dx, dy = deslocamento_rotulo(LADO_REGIAO[nome], raio_bolha(vol), nome)
        fig.add_annotation(x=ns, y=prazo, text=nome, showarrow=False,
            xshift=dx, yshift=-dy, xanchor="center", yanchor="middle",
            font={"size": FONTE_REGIAO, "color": TEXT})
    # Anotações nas bordas, fora das bolhas: prazo alvo embaixo à esquerda
    # (região sem pontos) e NS mínimo no topo, à direita da linha.
    fig.add_hline(y=2.5, line_dash="dot", line_color=AMBER, line_width=1,
        annotation_text="Prazo alvo 2,5d", annotation_font=ANOT,
        annotation_position="bottom left")
    fig.add_vline(x=94, line_dash="dot", line_color=GREEN, line_width=1,
        annotation_text="NS mín 94%", annotation_font=ANOT,
        annotation_position="top right")
    fig.update_layout(**{**BASE, "margin": {"l": 50, "r": 12, "t": 12, "b": 44}},
                      height=280, showlegend=False)
    fig.update_xaxes(ticksuffix="%", title_text="Nível de Serviço", range=[86, 98.5])
    fig.update_yaxes(title_text="Prazo Médio (dias)", range=[0.4, 7.4])
    return fig

def fig_atrasados() -> go.Figure:
    ds = [x.strftime("%d/%m") for x in d["datas"][-21:]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ds, y=d["atrasados"][-21:], name="Atrasados",
        mode="lines+markers", line={"color": RED,"width": 2}, marker={"size": 4},
        hovertemplate="%{x}<br>Atrasados: %{y}<extra></extra>"))
    fig.add_trace(go.Scatter(x=ds, y=d["devolvidos"][-21:], name="Devolvidos",
        mode="lines+markers", line={"color": AMBER,"width": 2,"dash": "dot"}, marker={"size": 4},
        hovertemplate="%{x}<br>Devolvidos: %{y}<extra></extra>"))
    fig.update_layout(**BASE, height=200)
    fig.update_xaxes(tickangle=-45, tickfont=TICK)
    return fig

# ─────────────────────────────────────────────────────────────────
#  LAYOUT PRINCIPAL
# ─────────────────────────────────────────────────────────────────
now = datetime.now()

# HEADER
st.markdown(f"""
<div class="app-header">
    <div>
        <div class="app-logo">Painel de Indicadores Logísticos</div>
        <div class="app-subtitle">KPIs de expedição, estoque e transportadoras</div>
    </div>
    <div>
        <div class="app-timestamp">{now.strftime('%d/%m/%Y  %H:%M')}</div>
        <div class="app-subtitle" style="text-align:right">Dados simulados</div>
    </div>
</div>
""", unsafe_allow_html=True)

# AVISO DE DADOS SIMULADOS
st.markdown(f'<div class="app-notice">{AVISO_SIMULADO}</div>', unsafe_allow_html=True)

# STATUS BAR
rc = d["ruptura_critica"]
at = d["anomaly_count"]
tc = d["trend_coef"]
st.markdown(f"""
<div class="status-bar">
    <span><span class="status-ok">◉</span> DADOS SIMULADOS</span>
    <span><span class="status-err">⚠</span> {at} ANOMALIAS (90d)</span>
    <span><span class="{'status-err' if rc>0 else 'status-ok'}">●</span> {rc} LINHA(S) CRÍTICA(S)</span>
    <span><span class="status-warn">{'▲' if tc>0 else '▼'}</span> TENDÊNCIA OTIF: {br(abs(tc), 4)}%/dia</span>
    <span>Ppk inferior={br(d['ppk_inf'])}</span>
</div>
""", unsafe_allow_html=True)

# ── KPI CARDS ─────────────────────────────────────────────────────
section("INDICADORES DE PERFORMANCE", f"Referência: {d['N']} dias")
mu_otif   = round(float(np.mean(d["otif"])), 1)
otif_7    = round(float(np.mean(d["otif"][-7:])), 1)
delta_7   = round(float(np.mean(d["otif"][-7:])) - float(np.mean(d["otif"][-14:-7])), 1)
lead_pr   = round(float(np.mean(d["lead_times"]["Própria"])), 2)

cards_html = "".join([
    kpi("OTIF (90d)",       br(mu_otif, 1),   "%",  delta=delta_7, delta_txt="vs sem.ant.",
        color=COR_FAIXA[faixa_otif(mu_otif)]),
    kpi("OTIF SEMANA",      br(otif_7, 1),    "%",
        color=COR_FAIXA[faixa_otif(otif_7)],
        sub=f"Prev. 14d: {br(d['fc'][-1], 1)}%"),
    kpi("FILL RATE",        br(97.8, 1),      "%",  delta=0.5, delta_txt="m/m", color=GREEN),
    kpi("LEAD TIME Própria",br(lead_pr),      "d",
        sub=f"Transportadora A: {br(round(float(np.mean(d['lead_times']['Transportadora A'])),1),1)}d"),
    kpi("ANOMALIAS",        f"{at}",          "ev", color=RED if at > 0 else GREEN,
        alert=at > 0, sub="Z-score MAD"),
    kpi("Ppk inferior",     br(d['ppk_inf']), "",
        color=GREEN if d['ppk_inf']>=1.33 else (AMBER if d['ppk_inf']>=1.0 else RED),
        sub="limite inferior 90%<br>Ppk inferior ≥ 1,33 = capaz"),
    kpi("LINHAS CRÍTICAS",  f"{rc}",          "lin",
        color=RED if rc>0 else GREEN, alert=rc>0, sub="Estoque <30% cap."),
])
st.markdown(f'<div class="kpi-grid">{cards_html}</div>', unsafe_allow_html=True)

# ── SPC ───────────────────────────────────────────────────────────
section("CONTROLE ESTATÍSTICO DE PROCESSO (CEP/SPC)",
        "OTIF: limites de valores individuais pela amplitude móvel dos resíduos, "
        "após retirar tendência e dia da semana; anomalias por MAD e previsão "
        "ilustrativa de 14 dias com faixa de 95%. Legenda: Lim. ±3σ = LSC/LIC "
        "pelos resíduos; Central = linha central (tendência + dia da semana); "
        "Tend. SG = suavização Savitzky-Golay; Prev. 14d = previsão (linha) "
        "com faixa de 95% (área âmbar)")
st.plotly_chart(fig_spc(), use_container_width=True, config=pconfig())

# CV Móvel
section("ESTABILIDADE DO PROCESSO",
        "Coeficiente de Variação Móvel 7 dias (processo estável: CV < 2%)", color=BLUE)
st.plotly_chart(fig_cv(), use_container_width=True, config=pconfig())

# ── PARETO + BOXPLOT ──────────────────────────────────────────────
section("ANÁLISE DE CAUSA RAIZ & TRANSPORTADORAS")
col1, col2 = st.columns([1, 1])
with col1:
    st.markdown("**Pareto: Causas de Atraso**", help="80% dos atrasos vêm de 20% das causas")
    st.plotly_chart(fig_pareto(), use_container_width=True, config=pconfig())
with col2:
    st.markdown("**Lead Time por Transportadora**", help="Distribuição boxplot: mediana + outliers")
    st.plotly_chart(fig_boxplot(), use_container_width=True, config=pconfig())

# ── ESTOQUE ───────────────────────────────────────────────────────
section("GESTÃO DE ESTOQUE",
        "Série temporal + Score de Risco de Ruptura por Linha")
st.plotly_chart(fig_estoque(), use_container_width=True, config=pconfig())

# Tabela de risco: título e tabela no mesmo bloco HTML (um único st.markdown),
# senão o navegador fecha o <div class="panel"> e sobra uma caixa vazia.
rows = ""
for linha in d["LINHAS"]:
    zona, tend, days = d["ruptura_scores"][linha]
    cor_zona = RED if zona<30 else (AMBER if zona<50 else GREEN)
    cor_tend = RED if tend<-20 else TEXT
    dias_txt = f"{days}d" if days<999 else "Estável"
    cor_days = RED if days<7 else TEXT
    status   = ("🔴 CRÍTICO" if zona<30 else "🟡 ATENÇÃO" if zona<50 else "🟢 OK")
    rows += f"""<tr>
        <td>{linha}</td>
        <td style="text-align:center;color:{cor_zona}">{br(zona, 1)}%</td>
        <td style="text-align:center;color:{cor_tend}">{'▼' if tend<0 else '▲'} {br(abs(tend), 1)} un/d</td>
        <td style="text-align:center;color:{cor_days}">{dias_txt}</td>
        <td style="text-align:center">{status}</td>
    </tr>"""

painel_risco = f"""
<div class="panel">
<div class="panel-title">SCORE DE RISCO DE RUPTURA</div>
<table class="risk-table">
    <thead><tr>
        <th>LINHA</th><th style="text-align:center">ZONA %</th>
        <th style="text-align:center">TEND./DIA</th>
        <th style="text-align:center">DIAS ATÉ MÍN.</th>
        <th style="text-align:center">STATUS</th>
    </tr></thead>
    <tbody>{rows}</tbody>
</table>
</div>"""
# Sem linhas em branco: no Markdown elas encerrariam o bloco HTML no meio.
painel_risco = "\n".join(linha for linha in painel_risco.splitlines() if linha.strip())
st.markdown(painel_risco, unsafe_allow_html=True)

# ── HEATMAP PRODUÇÃO ──────────────────────────────────────────────
section("EFICIÊNCIA PRODUTIVA POR TURNO",
        "% atingimento da meta de 25.000 un/turno, visão semanal")
st.plotly_chart(fig_heatmap(), use_container_width=True, config=pconfig())

# ── CORRELAÇÕES ───────────────────────────────────────────────────
section("ANÁLISE DE CORRELAÇÕES OPERACIONAIS", color=PURPLE)
col3, col4, col5 = st.columns([1, 1, 1])
with col3:
    fig_corr, r_frete_ocup = fig_scatter_corr()
    # Etiqueta em <span> no tema escuro (código inline do Markdown sai branco).
    st.markdown(f'**Custo Frete vs Ocupação** <span class="stat-tag">r={br(r_frete_ocup, 3)}</span>',
                unsafe_allow_html=True)
    st.plotly_chart(fig_corr, use_container_width=True, config=pconfig())
with col4:
    st.markdown(f'**Distribuição OTIF** <span class="stat-tag">μ={br(d["mu_o"], 1)}% '
                f'σ={br(d["sigma_o"])}</span>', unsafe_allow_html=True)
    st.plotly_chart(fig_hist_otif(), use_container_width=True, config=pconfig())
with col5:
    st.markdown("**NS vs Prazo por Região** *(tamanho = volume)*")
    st.plotly_chart(fig_bubble_regiao(), use_container_width=True, config=pconfig())

# ── ATRASOS ───────────────────────────────────────────────────────
section("PEDIDOS ATRASADOS vs DEVOLVIDOS", "Últimos 21 dias")
st.plotly_chart(fig_atrasados(), use_container_width=True, config=pconfig())

# RODAPÉ
st.markdown("""
<div class="app-footer">
    Metodologias: SPC (3σ) · Z-score MAD · Savitzky-Golay · Regressão Linear · KDE · Pareto · Ppk inferior<br>
    Wdenildo Júnior, Analista de Dados | Python + Streamlit + Plotly + SciPy
</div>
""", unsafe_allow_html=True)
