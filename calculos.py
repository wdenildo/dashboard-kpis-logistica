"""
Cálculos estatísticos do Painel de Indicadores Logísticos.

Funções puras, sem nenhuma dependência da interface (Streamlit/Plotly), para que
possam ser testadas isoladamente. O `app.py` importa tudo daqui.

Resumo dos métodos:
- Ppk inferior: (média - LIE) / (3 * desvio amostral). O OTIF é "quanto maior,
  melhor" e só tem limite inferior de especificação (LIE = 90%).
- Modelo do OTIF: tendência linear + efeito do dia da semana (dummies),
  ajustado por mínimos quadrados ordinários.
- Gráfico de controle de valores individuais sobre os resíduos desse modelo:
  sigma = média das amplitudes móveis (pares consecutivos) / d2, com d2 = 1,128.
  Em unidades de OTIF: linha central = valor ajustado; LSC = min(ajustado + 3σ, 100);
  LIC = ajustado - 3σ.
- Previsão: mesmo modelo, com faixa de previsão de 95% para uma nova observação,
  ŷ ± t(0,975; n - p) · s · sqrt(1 + x0' (X'X)^-1 x0).
- Anomalias: Z-score robusto pela mediana e MAD.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

Vetor = npt.NDArray[np.float64]

SEMENTE = 2025
N_DIAS = 90
HORIZONTE = 14
LIE_OTIF = 90.0          # limite inferior de especificação do OTIF (%)
TETO_OTIF = 100.0        # OTIF não passa de 100%
PISO_OTIF = 0.0          # nem fica abaixo de 0%
D2_AMPLITUDE = 1.128     # constante d2 para amplitude móvel de 2 pontos
LIMIAR_MAD = 2.5         # |Z robusto| acima disso é anomalia
ROTULO_MAD = "Anomalia (MAD)"

# Eventos simulados (índice do dia -> rótulo). Todos fictícios.
ANOMALIAS_SIMULADAS: dict[int, str] = {
    12: "Paralisação transportadora",
    34: "Ruptura Linha B",
    57: "Greve parcial expedição",
    78: "Falha WMS",
}


# ─────────────────────────────────────────────────────────────────
#  Validação
# ─────────────────────────────────────────────────────────────────
def _vetor(valores: Sequence[float] | npt.ArrayLike, nome: str, minimo: int) -> Vetor:
    """Converte para vetor float 1D e valida tamanho mínimo e valores finitos."""
    try:
        arr = np.asarray(valores, dtype=float).ravel()
    except (TypeError, ValueError) as erro:
        raise ValueError(f"{nome}: valores não numéricos") from erro
    if arr.size < minimo:
        raise ValueError(f"{nome}: são necessários pelo menos {minimo} valores")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{nome}: há valores ausentes ou infinitos")
    return arr


# ─────────────────────────────────────────────────────────────────
#  Dados simulados
# ─────────────────────────────────────────────────────────────────
def gerar_otif(rng: np.random.RandomState) -> tuple[Vetor, dict[int, str]]:
    """Gera os 90 dias de OTIF simulado: tendência + padrão semanal + ruído + quedas.

    Usa o gerador recebido (consome a sequência aleatória dele), para que o
    restante dos dados do painel continue a mesma sequência da semente.
    """
    t = np.arange(N_DIAS)
    tendencia = np.linspace(91.5, 95.2, N_DIAS)
    semanal = 1.2 * np.sin(2 * np.pi * t / 7)
    otif = np.clip(tendencia + semanal + rng.normal(0, 1.0, N_DIAS), 82, 99.5)
    for i in ANOMALIAS_SIMULADAS:
        otif[i] -= rng.uniform(5, 11)
    return otif, dict(ANOMALIAS_SIMULADAS)


def dias_da_semana(datas: Sequence[pd.Timestamp] | pd.DatetimeIndex) -> npt.NDArray[np.int64]:
    """Dia da semana de cada data (0 = segunda ... 6 = domingo)."""
    return np.asarray(pd.DatetimeIndex(datas).day_of_week, dtype=np.int64)


def datas_futuras(datas: Sequence[pd.Timestamp] | pd.DatetimeIndex, horizonte: int) -> pd.DatetimeIndex:
    """Datas diárias seguintes à última data observada."""
    idx = pd.DatetimeIndex(datas)
    if len(idx) == 0:
        raise ValueError("datas: lista vazia")
    return pd.date_range(start=idx[-1] + pd.Timedelta(days=1), periods=horizonte, freq="D")


# ─────────────────────────────────────────────────────────────────
#  Capacidade
# ─────────────────────────────────────────────────────────────────
def ppk_inferior(valores: Sequence[float] | npt.ArrayLike, lie: float = LIE_OTIF) -> float:
    """Ppk inferior = (média - LIE) / (3 * desvio padrão amostral, ddof=1).

    Índice de desempenho só com limite inferior, adequado a um indicador
    "quanto maior, melhor" como o OTIF.
    """
    x = _vetor(valores, "valores", 2)
    desvio = float(np.std(x, ddof=1))
    if desvio == 0:
        raise ValueError("valores: desvio padrão zero, índice indefinido")
    return (float(np.mean(x)) - lie) / (3 * desvio)


# ─────────────────────────────────────────────────────────────────
#  Modelo tendência + dia da semana
# ─────────────────────────────────────────────────────────────────
def matriz_modelo(tempo: npt.ArrayLike, dias_semana: npt.ArrayLike) -> Vetor:
    """Matriz X: intercepto, tempo e 6 dummies de dia da semana (segunda é a base)."""
    t = np.asarray(tempo, dtype=float).ravel()
    dow = np.asarray(dias_semana).ravel()
    if t.size != dow.size:
        raise ValueError("tempo e dias_semana com tamanhos diferentes")
    if dow.size and (np.any(dow < 0) or np.any(dow > 6)):
        raise ValueError("dias_semana deve estar entre 0 e 6")
    dummies = [(dow == k).astype(float) for k in range(1, 7)]
    return np.column_stack([np.ones_like(t), t, *dummies])


@dataclass(frozen=True)
class AjusteModelo:
    """Resultado do ajuste por mínimos quadrados do modelo tendência + dia da semana."""

    beta: Vetor           # coeficientes (intercepto, inclinação/dia, 6 dummies)
    ajustado: Vetor       # valores ajustados nos dias observados
    residuos: Vetor       # observado - ajustado
    xtx_inv: Vetor        # (X'X)^-1
    s: float              # erro padrão residual
    gl: int               # graus de liberdade dos resíduos (n - p)

    @property
    def inclinacao(self) -> float:
        """Tendência em pontos percentuais por dia, com o dia da semana fixo."""
        return float(self.beta[1])


def ajustar_modelo(
    otif: Sequence[float] | npt.ArrayLike,
    datas: Sequence[pd.Timestamp] | pd.DatetimeIndex,
) -> AjusteModelo:
    """Ajusta OTIF = tendência linear + efeito do dia da semana por mínimos quadrados."""
    y = _vetor(otif, "otif", 2)
    dow = dias_da_semana(datas)
    if dow.size != y.size:
        raise ValueError("otif e datas com tamanhos diferentes")
    X = matriz_modelo(np.arange(y.size), dow)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    gl = int(y.size - np.linalg.matrix_rank(X))
    if gl < 1:
        raise ValueError("otif: observações insuficientes para o modelo")
    ajustado = X @ beta
    residuos = y - ajustado
    s = float(np.sqrt(np.sum(residuos**2) / gl))
    return AjusteModelo(beta, ajustado, residuos, np.linalg.pinv(X.T @ X), s, gl)


# ─────────────────────────────────────────────────────────────────
#  Gráfico de controle (valores individuais)
# ─────────────────────────────────────────────────────────────────
def sigma_amplitude_movel(residuos: Sequence[float] | npt.ArrayLike) -> float:
    """sigma = média das amplitudes móveis |r(t) - r(t-1)| / 1,128."""
    r = _vetor(residuos, "residuos", 2)
    return float(np.mean(np.abs(np.diff(r))) / D2_AMPLITUDE)


def limites_controle(
    central: Sequence[float] | npt.ArrayLike,
    sigma: float,
    teto: float = TETO_OTIF,
) -> tuple[Vetor, Vetor]:
    """LSC(t) = min(central(t) + 3σ, teto) e LIC(t) = central(t) - 3σ."""
    c = _vetor(central, "central", 1)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma deve ser finito e não negativo")
    return np.minimum(c + 3 * sigma, teto), c - 3 * sigma


@dataclass(frozen=True)
class CartaControle:
    """Linha central variável e limites ±3σ do gráfico de valores individuais."""

    central: Vetor
    lsc: Vetor
    lic: Vetor
    sigma: float
    residuos: Vetor


def grafico_controle(
    otif: Sequence[float] | npt.ArrayLike,
    datas: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    teto: float = TETO_OTIF,
) -> CartaControle:
    """Limites de controle sobre os resíduos do modelo, expressos em unidades de OTIF."""
    ajuste = ajustar_modelo(otif, datas)
    sigma = sigma_amplitude_movel(ajuste.residuos)
    lsc, lic = limites_controle(ajuste.ajustado, sigma, teto)
    return CartaControle(ajuste.ajustado, lsc, lic, sigma, ajuste.residuos)


# ─────────────────────────────────────────────────────────────────
#  Distribuição t de Student (sem dependências além da biblioteca padrão)
# ─────────────────────────────────────────────────────────────────
def _fracao_continua_beta(x: float, a: float, b: float) -> float:
    """Fração continuada da função beta incompleta (método de Lentz modificado)."""
    minimo = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > minimo else minimo)
    h = d
    for m in range(1, 501):
        m2 = 2 * m
        for aa in (
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > minimo else minimo)
            c = 1.0 + aa / c
            c = c if abs(c) > minimo else minimo
            delta = d * c
            h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _beta_incompleta(x: float, a: float, b: float) -> float:
    """Função beta incompleta regularizada I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_frente = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    frente = math.exp(log_frente)
    if x < (a + 1.0) / (a + b + 2.0):
        return frente * _fracao_continua_beta(x, a, b) / a
    return 1.0 - frente * _fracao_continua_beta(1.0 - x, b, a) / b


def acumulada_t(valor: float, gl: float) -> float:
    """P(T <= valor) para T com distribuição t de Student com `gl` graus de liberdade."""
    if gl <= 0:
        raise ValueError("gl deve ser positivo")
    cauda = 0.5 * _beta_incompleta(gl / (gl + valor * valor), gl / 2.0, 0.5)
    return 1.0 - cauda if valor >= 0 else cauda


def quantil_t(prob: float, gl: float) -> float:
    """Quantil da t de Student: valor q com P(T <= q) = prob (busca por bisseção)."""
    if not 0.0 < prob < 1.0:
        raise ValueError("prob deve estar entre 0 e 1")
    if gl <= 0:
        raise ValueError("gl deve ser positivo")
    if prob < 0.5:
        return -quantil_t(1.0 - prob, gl)
    baixo, alto = 0.0, 1.0
    while acumulada_t(alto, gl) < prob:
        baixo, alto = alto, alto * 2.0
    for _ in range(200):
        meio = (baixo + alto) / 2.0
        if acumulada_t(meio, gl) < prob:
            baixo = meio
        else:
            alto = meio
        if alto - baixo < 1e-12:
            break
    return (baixo + alto) / 2.0


# ─────────────────────────────────────────────────────────────────
#  Previsão
# ─────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Previsao:
    """Previsão pontual e faixa de previsão para novas observações."""

    datas: pd.DatetimeIndex
    prevista: Vetor
    inferior: Vetor
    superior: Vetor


def previsao_otif(
    otif: Sequence[float] | npt.ArrayLike,
    datas: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    horizonte: int = HORIZONTE,
    nivel: float = 0.95,
    teto: float = TETO_OTIF,
    piso: float = PISO_OTIF,
) -> Previsao:
    """Previsão ilustrativa com tendência + dia da semana e faixa de previsão.

    Faixa: ŷ ± t((1 + nivel)/2; n - p) · s · sqrt(1 + x0' (X'X)^-1 x0).
    Previsão e faixa são limitadas ao intervalo [piso, teto].
    """
    if horizonte < 1:
        raise ValueError("horizonte deve ser pelo menos 1")
    if not 0 < nivel < 1:
        raise ValueError("nivel deve estar entre 0 e 1")
    ajuste = ajustar_modelo(otif, datas)
    n = ajuste.ajustado.size
    futuras = datas_futuras(datas, horizonte)
    X0 = matriz_modelo(np.arange(n, n + horizonte), dias_da_semana(futuras))
    y0 = X0 @ ajuste.beta
    alavanca = np.einsum("ij,jk,ik->i", X0, ajuste.xtx_inv, X0)
    quantil = quantil_t((1 + nivel) / 2, ajuste.gl)
    meia = quantil * ajuste.s * np.sqrt(1 + alavanca)
    return Previsao(
        datas=futuras,
        prevista=np.clip(y0, piso, teto),
        inferior=np.clip(y0 - meia, piso, teto),
        superior=np.clip(y0 + meia, piso, teto),
    )


# ─────────────────────────────────────────────────────────────────
#  Anomalias
# ─────────────────────────────────────────────────────────────────
def detectar_anomalias_mad(
    valores: Sequence[float] | npt.ArrayLike,
    limiar: float = LIMIAR_MAD,
) -> npt.NDArray[np.bool_]:
    """|0,6745 · (x - mediana) / MAD| > limiar. Entrada vazia devolve vetor vazio."""
    x = _vetor(valores, "valores", 0)
    if x.size == 0:
        return np.zeros(0, dtype=bool)
    mediana = np.median(x)
    mad = np.median(np.abs(x - mediana))
    z_robusto = 0.6745 * (x - mediana) / (mad + 1e-9)
    return np.abs(z_robusto) > limiar


def pontos_anotados(
    anomalias: Sequence[bool] | npt.ArrayLike,
    rotulos: Mapping[int, str],
) -> list[tuple[int, str]]:
    """Pontos a anotar: só os detectados pelo MAD.

    Usa o rótulo simulado quando existe; senão, "Anomalia (MAD)". Rótulo
    simulado de ponto não detectado não aparece.
    """
    marcados = np.flatnonzero(np.asarray(anomalias, dtype=bool))
    return [(int(i), rotulos.get(int(i), ROTULO_MAD)) for i in marcados]


META_OTIF = 95.0  # meta de OTIF (%)


def faixa_otif(valor: float) -> str:
    """Faixa de cor dos cartões de OTIF: 'ok' (>= meta 95%), 'atencao' (>= LIE 90%) ou 'critico'."""
    if valor >= META_OTIF:
        return "ok"
    if valor >= LIE_OTIF:
        return "atencao"
    return "critico"


def formatar_ptbr(valor: float, casas: int = 2) -> str:
    """Número no padrão pt-BR: vírgula decimal e ponto de milhar (ex.: 1,33 e 15.000)."""
    return f"{valor:,.{casas}f}".translate(str.maketrans(",.", ".,"))

