"""Testes dos cálculos estatísticos do painel (sem depender da interface)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Põe a raiz do projeto no caminho de importação: assim "pytest" funciona a
# partir da raiz sem arquivo de configuração extra.
RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from calculos import (
    D2_AMPLITUDE,
    HORIZONTE,
    ROTULO_MAD,
    SEMENTE,
    acumulada_t,
    ajustar_modelo,
    detectar_anomalias_mad,
    faixa_otif,
    formatar_ptbr,
    gerar_otif,
    grafico_controle,
    limites_controle,
    pontos_anotados,
    ppk_inferior,
    previsao_otif,
    quantil_t,
    sigma_amplitude_movel,
)

DATAS = pd.date_range("2025-01-06", periods=90, freq="D")  # datas fictícias e fixas
DOW = np.asarray(DATAS.day_of_week)


@pytest.fixture(scope="module")
def simulado() -> tuple[np.ndarray, dict[int, str]]:
    return gerar_otif(np.random.RandomState(SEMENTE))


@pytest.fixture(scope="module")
def perto_de_100() -> np.ndarray:
    rng = np.random.RandomState(7)
    return np.clip(99.3 + rng.normal(0, 0.6, 90), 97, 100)


# ─────────────────────────────────────────────────────────────────
#  Ppk inferior
# ─────────────────────────────────────────────────────────────────
def test_ppk_inferior_exemplo_calculado_a_mao() -> None:
    # média 92, desvio amostral 1 -> (92 - 90) / (3 * 1) = 0,6667
    assert ppk_inferior([91.0, 92.0, 93.0]) == pytest.approx(2 / 3)


def test_ppk_inferior_usa_desvio_amostral() -> None:
    valores = [91.0, 92.0, 93.0]
    desvio_populacional = float(np.std(valores))  # ddof=0 daria 0,8165
    assert ppk_inferior(valores) != pytest.approx(2 / (3 * desvio_populacional))
    assert ppk_inferior(valores) == pytest.approx(2 / (3 * np.std(valores, ddof=1)))


def test_ppk_inferior_aceita_outro_limite() -> None:
    assert ppk_inferior([94.0, 96.0], lie=92.0) == pytest.approx(3 / (3 * np.sqrt(2)))


def test_ppk_inferior_negativo_abaixo_do_limite() -> None:
    assert ppk_inferior([85.0, 86.0, 87.0]) < 0


@pytest.mark.parametrize("entrada", [[], [92.0], [93.0, 93.0, 93.0], ["a", "b"], [91.0, np.nan]])
def test_ppk_inferior_entrada_invalida(entrada: list[object]) -> None:
    with pytest.raises(ValueError):
        ppk_inferior(entrada)


# ─────────────────────────────────────────────────────────────────
#  Gráfico de controle
# ─────────────────────────────────────────────────────────────────
def test_sigma_por_amplitude_movel_exemplo_simples() -> None:
    # amplitudes móveis: |1-0|, |3-1|, |2-3| = 1, 2, 1 -> média 4/3
    assert D2_AMPLITUDE == 1.128
    assert sigma_amplitude_movel([0.0, 1.0, 3.0, 2.0]) == pytest.approx((4 / 3) / 1.128)


def test_sigma_serie_constante_e_zero() -> None:
    assert sigma_amplitude_movel([5.0, 5.0, 5.0]) == 0.0


@pytest.mark.parametrize("entrada", [[], [1.0], [1.0, np.inf]])
def test_sigma_entrada_invalida(entrada: list[float]) -> None:
    with pytest.raises(ValueError):
        sigma_amplitude_movel(entrada)


def test_limites_acompanham_linha_central_e_teto() -> None:
    lsc, lic = limites_controle([99.0, 95.0, 96.5], sigma=1.0)
    np.testing.assert_allclose(lsc, [100.0, 98.0, 99.5])
    np.testing.assert_allclose(lic, [96.0, 92.0, 93.5])


@pytest.mark.parametrize("sigma", [-1.0, float("nan")])
def test_limites_sigma_invalido(sigma: float) -> None:
    with pytest.raises(ValueError):
        limites_controle([95.0], sigma=sigma)


def test_limites_central_vazia() -> None:
    with pytest.raises(ValueError):
        limites_controle([], sigma=1.0)


def test_lsc_nunca_passa_de_100_com_serie_perto_de_100(perto_de_100: np.ndarray) -> None:
    carta = grafico_controle(perto_de_100, DATAS)
    assert np.all(carta.lsc <= 100.0)
    assert np.any(carta.central + 3 * carta.sigma > 100.0)  # o teto foi de fato aplicado


def test_carta_do_painel_usa_residuos_do_modelo(simulado: tuple[np.ndarray, dict[int, str]]) -> None:
    otif, _ = simulado
    carta = grafico_controle(otif, DATAS)
    ajuste = ajustar_modelo(otif, DATAS)
    np.testing.assert_allclose(carta.central, ajuste.ajustado)
    np.testing.assert_allclose(carta.residuos, otif - ajuste.ajustado)
    assert carta.sigma == pytest.approx(np.mean(np.abs(np.diff(carta.residuos))) / 1.128)
    np.testing.assert_allclose(carta.lic, carta.central - 3 * carta.sigma)
    np.testing.assert_allclose(carta.lsc, np.minimum(carta.central + 3 * carta.sigma, 100.0))
    assert np.ptp(carta.central) > 1.0  # linha central varia no tempo
    assert np.all(carta.lsc <= 100.0)


def test_modelo_recupera_tendencia_e_dia_da_semana_exatos() -> None:
    efeito = np.array([0.0, 1.0, -0.5, 0.3, 0.8, -1.2, 0.4])
    t = np.arange(90)
    y = 80 + 0.05 * t + efeito[DOW]
    ajuste = ajustar_modelo(y, DATAS)
    assert ajuste.inclinacao == pytest.approx(0.05)
    np.testing.assert_allclose(ajuste.residuos, 0.0, atol=1e-9)


def test_modelo_tamanhos_diferentes() -> None:
    with pytest.raises(ValueError):
        ajustar_modelo([90.0] * 10, DATAS)


def test_modelo_poucas_observacoes() -> None:
    with pytest.raises(ValueError):
        ajustar_modelo([90.0, 91.0, 92.0], DATAS[:3])


# ─────────────────────────────────────────────────────────────────
#  Previsão
# ─────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("prob", "gl", "esperado"),
    [
        (0.975, 1, 12.706205),   # valores de tabela da t de Student
        (0.975, 10, 2.228139),
        (0.95, 5, 2.015048),
        (0.975, 82, 1.989319),
        (0.5, 7, 0.0),
    ],
)
def test_quantil_t_bate_com_tabela(prob: float, gl: int, esperado: float) -> None:
    assert quantil_t(prob, gl) == pytest.approx(esperado, abs=1e-5)


def test_quantil_t_simetrico_e_inverso_da_acumulada() -> None:
    assert quantil_t(0.025, 12) == pytest.approx(-quantil_t(0.975, 12))
    assert acumulada_t(quantil_t(0.9, 30), 30) == pytest.approx(0.9, abs=1e-10)


@pytest.mark.parametrize(("prob", "gl"), [(0.0, 5), (1.0, 5), (0.9, 0)])
def test_quantil_t_entrada_invalida(prob: float, gl: int) -> None:
    with pytest.raises(ValueError):
        quantil_t(prob, gl)


@pytest.mark.parametrize("serie", ["simulado", "perto_de_100"])
def test_previsao_limitada_a_100_e_faixa_contem_previsto(
    serie: str, request: pytest.FixtureRequest
) -> None:
    valor = request.getfixturevalue(serie)
    otif = valor[0] if isinstance(valor, tuple) else valor
    prev = previsao_otif(otif, DATAS)
    assert len(prev.prevista) == len(prev.inferior) == len(prev.superior) == 14
    assert HORIZONTE == 14
    for vetor in (prev.prevista, prev.inferior, prev.superior):
        assert np.all(vetor <= 100.0)
        assert np.all(vetor >= 0.0)
    assert np.all(prev.inferior <= prev.prevista)
    assert np.all(prev.prevista <= prev.superior)


def test_previsao_datas_seguem_o_ultimo_dia() -> None:
    otif = np.linspace(90, 93, 90) + np.sin(np.arange(90))
    prev = previsao_otif(otif, DATAS)
    assert prev.datas[0] == DATAS[-1] + pd.Timedelta(days=1)
    assert len(prev.datas) == 14


def test_previsao_sem_ruido_e_exata_e_faixa_nula() -> None:
    efeito = np.array([0.0, 1.0, -0.5, 0.3, 0.8, -1.2, 0.4])
    y = 60 + 0.1 * np.arange(90) + efeito[DOW]
    prev = previsao_otif(y, DATAS)
    futuras = pd.date_range(DATAS[-1] + pd.Timedelta(days=1), periods=14, freq="D")
    esperado = 60 + 0.1 * np.arange(90, 104) + efeito[np.asarray(futuras.day_of_week)]
    np.testing.assert_allclose(prev.prevista, esperado, atol=1e-8)
    np.testing.assert_allclose(prev.superior - prev.inferior, 0.0, atol=1e-6)


def test_previsao_faixa_cresce_com_o_ruido() -> None:
    rng = np.random.RandomState(1)
    base = 60 + 0.1 * np.arange(90)
    estreita = previsao_otif(base + rng.normal(0, 0.5, 90), DATAS)
    larga = previsao_otif(base + rng.normal(0, 3.0, 90), DATAS)
    assert np.all((larga.superior - larga.inferior) > (estreita.superior - estreita.inferior))


@pytest.mark.parametrize("horizonte", [0, -3])
def test_previsao_horizonte_invalido(horizonte: int) -> None:
    with pytest.raises(ValueError):
        previsao_otif(np.linspace(90, 95, 90), DATAS, horizonte=horizonte)


def test_previsao_entrada_vazia() -> None:
    with pytest.raises(ValueError):
        previsao_otif([], DATAS[:0])


# ─────────────────────────────────────────────────────────────────
#  Anomalias e anotações
# ─────────────────────────────────────────────────────────────────
def test_anotados_sao_subconjunto_dos_detectados(simulado: tuple[np.ndarray, dict[int, str]]) -> None:
    otif, rotulos = simulado
    detectados = detectar_anomalias_mad(otif)
    anotados = {i for i, _ in pontos_anotados(detectados, rotulos)}
    assert anotados <= set(np.flatnonzero(detectados).tolist())


def test_anotacao_usa_rotulo_ou_texto_padrao() -> None:
    detectados = np.array([False, True, False, True, False])
    rotulos = {1: "Evento simulado X", 2: "Evento não detectado"}
    assert pontos_anotados(detectados, rotulos) == [(1, "Evento simulado X"), (3, ROTULO_MAD)]


def test_anotacao_sem_deteccao_nao_mostra_rotulo() -> None:
    assert pontos_anotados(np.zeros(5, dtype=bool), {2: "Evento simulado"}) == []


def test_anotacao_entrada_vazia() -> None:
    assert pontos_anotados([], {}) == []


def test_mad_detecta_queda_isolada() -> None:
    valores = np.array([95.0, 95.5, 94.8, 95.2, 80.0, 95.1, 94.9])
    assert np.flatnonzero(detectar_anomalias_mad(valores)).tolist() == [4]


def test_mad_entrada_vazia_e_invalida() -> None:
    assert detectar_anomalias_mad([]).size == 0
    with pytest.raises(ValueError):
        detectar_anomalias_mad(["x"])


# ─────────────────────────────────────────────────────────────────
#  Arquivo inexistente
# ─────────────────────────────────────────────────────────────────
def test_modulo_inexistente_gera_erro(tmp_path: Path) -> None:
    caminho = tmp_path / "nao_existe.py"
    spec = importlib.util.spec_from_file_location("nao_existe", caminho)
    assert spec is not None and spec.loader is not None
    modulo = importlib.util.module_from_spec(spec)
    with pytest.raises(FileNotFoundError):
        spec.loader.exec_module(modulo)


# ─────────────────────────────────────────────────────────────────
#  Faixa de cor dos cartões de OTIF e formatação pt-BR
# ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("valor", "faixa"),
    [(100.0, "ok"), (95.0, "ok"), (94.9, "atencao"), (94.7, "atencao"), (92.9, "atencao"),
     (90.0, "atencao"), (89.9, "critico"), (80.0, "critico")],
)
def test_faixa_otif_mesma_regra_para_os_dois_cartoes(valor: float, faixa: str) -> None:
    assert faixa_otif(valor) == faixa


def test_faixa_otif_do_painel() -> None:
    # 92,9% (90 dias) e 94,7% (semana) ficam os dois na mesma faixa
    assert faixa_otif(92.9) == faixa_otif(94.7) == "atencao"


@pytest.mark.parametrize(
    ("valor", "casas", "texto"),
    [(92.9, 1, "92,9"), (0.4024, 2, "0,40"), (15000, 0, "15.000"),
     (1234567.891, 2, "1.234.567,89"), (-0.05, 2, "-0,05"), (1.14, 2, "1,14")],
)
def test_formatar_ptbr(valor: float, casas: int, texto: str) -> None:
    assert formatar_ptbr(valor, casas) == texto
