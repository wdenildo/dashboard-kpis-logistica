"""Posição dos rótulos dos gráficos, calculada em pixels (sem depender do Plotly).

O app usa estas funções para colocar as etiquetas; os testes usam as mesmas
funções para simular a área de plotagem no desktop (1440 px) e no celular
(390 px) e conferir que nenhum rótulo cobre bolha, ponto, seta ou outro rótulo.

Convenção: pixels com origem no canto superior esquerdo da área de plotagem,
x cresce para a direita e y cresce para baixo (como ax/ay do Plotly).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# Fonte monoespaçada: cada caractere ocupa cerca de 0,6 em; o Plotly usa 1,3 em
# de altura por linha de texto.
LARGURA_CARACTERE = 0.6
ALTURA_LINHA = 1.3

# ── Etiquetas de anomalia do gráfico de controle ──
FONTE_ANOMALIA = 9
MARGEM_ANOMALIA = 2.0    # borderpad (1 px) + borda (1 px) de cada lado da caixa
LIMITE_LINHA = 16        # rótulo maior que isso é quebrado em duas linhas
AY_ABAIXO = 30           # etiqueta abaixo do ponto (pixels, positivo = para baixo)
AY_ACIMA = -34           # etiqueta acima do ponto
AX_INICIO = 24           # desloca para a direita os pontos do início do eixo
FRACAO_INICIO = 0.2      # "início do eixo" = primeiros 20% dos dias observados
RAIO_MARCADOR = 4.0      # marcador de anomalia tem 8 px de diâmetro

# ── Rótulos do gráfico de bolhas por região ──
FONTE_REGIAO = 10
FOLGA_REGIAO = 5.0       # espaço entre a borda da bolha e o texto
ESCALA_BOLHA = 350.0     # diâmetro da bolha (px) = volume / ESCALA_BOLHA
BORDA_BOLHA = 2.0        # largura da borda do marcador
# Lado de cada nome em relação à própria bolha. Norte e Centro-Oeste ficam
# quase no mesmo ponto (NS 93,8% e 94,0%) e encostados na linha de 94%: um nome
# vai para a esquerda, outro para a direita, e as linhas não cruzam o texto.
# Nordeste (bolha grande, perto da borda direita no celular) fica acima.
LADO_REGIAO: dict[str, str] = {
    "Nordeste": "acima",
    "Norte": "esquerda",
    "Sudeste": "esquerda",
    "Centro-Oeste": "direita",
    "Sul": "direita",
}
LADOS = ("acima", "abaixo", "esquerda", "direita")


# ─────────────────────────────────────────────────────────────────
#  Geometria básica
# ─────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Caixa:
    """Retângulo em pixels (x0 < x1, y0 < y1)."""

    x0: float
    y0: float
    x1: float
    y1: float

    @classmethod
    def centrada(cls, cx: float, cy: float, largura: float, altura: float) -> Caixa:
        return cls(cx - largura / 2, cy - altura / 2, cx + largura / 2, cy + altura / 2)

    def sobrepoe(self, outra: Caixa, folga: float = 0.0) -> bool:
        """Verdadeiro se as caixas se tocam, considerando uma folga mínima entre elas."""
        return not (
            self.x1 + folga <= outra.x0 or outra.x1 + folga <= self.x0
            or self.y1 + folga <= outra.y0 or outra.y1 + folga <= self.y0
        )

    def contem(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

    def dentro(self, largura: float, altura: float) -> bool:
        """Verdadeiro se a caixa cabe inteira em [0, largura] x [0, altura]."""
        return self.x0 >= 0 and self.y0 >= 0 and self.x1 <= largura and self.y1 <= altura

    def distancia(self, x: float, y: float) -> float:
        """Distância do ponto até a caixa (0 se estiver dentro)."""
        dx = max(self.x0 - x, 0.0, x - self.x1)
        dy = max(self.y0 - y, 0.0, y - self.y1)
        return math.hypot(dx, dy)


@dataclass(frozen=True)
class Eixos:
    """Área de plotagem em pixels e intervalo dos eixos, para converter dados em pixels."""

    largura: float
    altura: float
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def __post_init__(self) -> None:
        if self.largura <= 0 or self.altura <= 0:
            raise ValueError("área de plotagem: largura e altura devem ser positivas")
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("eixos: intervalo vazio ou invertido")

    def px(self, x: float, y: float) -> tuple[float, float]:
        px = (x - self.x_min) / (self.x_max - self.x_min) * self.largura
        py = (self.y_max - y) / (self.y_max - self.y_min) * self.altura
        return px, py


def tamanho_texto(texto: str, fonte: float, margem: float = 0.0) -> tuple[float, float]:
    """Largura e altura aproximadas (px) de um texto monoespaçado; '<br>' quebra linha."""
    if fonte <= 0:
        raise ValueError("fonte: tamanho deve ser positivo")
    linhas = texto.split("<br>")
    if not any(linha.strip() for linha in linhas):
        raise ValueError("texto: vazio")
    largura = max(len(linha) for linha in linhas) * LARGURA_CARACTERE * fonte + 2 * margem
    altura = len(linhas) * ALTURA_LINHA * fonte + 2 * margem
    return largura, altura


def quebrar_rotulo(texto: str, limite: int = LIMITE_LINHA) -> str:
    """Quebra em duas linhas ('<br>') o rótulo maior que o limite, no espaço mais central."""
    if limite <= 0:
        raise ValueError("limite: deve ser positivo")
    texto = texto.strip()
    if len(texto) <= limite or " " not in texto:
        return texto
    meio = len(texto) / 2
    espacos = [i for i, c in enumerate(texto) if c == " "]
    corte = min(espacos, key=lambda i: abs(i - meio))
    return f"{texto[:corte]}<br>{texto[corte + 1:]}"


def segmento_cruza_caixa(
    inicio: tuple[float, float], fim: tuple[float, float], caixa: Caixa, passos: int = 400,
) -> bool:
    """Verdadeiro se algum ponto do segmento (amostrado) cai dentro da caixa."""
    (xa, ya), (xb, yb) = inicio, fim
    for k in range(passos + 1):
        t = k / passos
        if caixa.contem(xa + (xb - xa) * t, ya + (yb - ya) * t):
            return True
    return False


# ─────────────────────────────────────────────────────────────────
#  Etiquetas de anomalia (gráfico de controle)
# ─────────────────────────────────────────────────────────────────
def deslocamentos_anomalias(indices: Sequence[int], n_dias: int) -> list[tuple[int, int]]:
    """(ax, ay) em pixels de cada etiqueta de anomalia, na ordem dos índices.

    As etiquetas alternam abaixo e acima do ponto, com seta vertical: as setas
    de baixo só passam por etiquetas de baixo e as de cima por etiquetas de
    cima. Rótulos longos vão em duas linhas (quebrar_rotulo), então nenhuma
    caixa alcança a coluna do ponto anotado vizinho, nem no celular. Pontos no
    início do eixo deslocam a etiqueta para a direita, para não cortar na borda.
    """
    if n_dias <= 0:
        raise ValueError("n_dias: deve ser positivo")
    saida: list[tuple[int, int]] = []
    for k, i in enumerate(indices):
        if not 0 <= i < n_dias:
            raise ValueError(f"índice fora do intervalo: {i}")
        ax = AX_INICIO if i < FRACAO_INICIO * n_dias else 0
        ay = AY_ABAIXO if k % 2 == 0 else AY_ACIMA
        saida.append((ax, ay))
    return saida


def conflitos_anomalias(
    eixos: Eixos,
    indices: Sequence[int],
    valores: Sequence[float],
    textos: Sequence[str],
    deslocamentos: Sequence[tuple[float, float]],
    folga: float = 2.0,
) -> list[str]:
    """Lista os problemas de leitura das etiquetas de anomalia (vazia = tudo certo).

    Confere: caixa dentro da área de plotagem; caixas sem sobreposição; caixa
    sem cobrir nenhum ponto anotado; seta (do centro da caixa até o ponto) sem
    atravessar outra caixa.
    """
    if not (len(indices) == len(valores) == len(textos) == len(deslocamentos)):
        raise ValueError("listas de tamanhos diferentes")
    pontos = [eixos.px(i, v) for i, v in zip(indices, valores, strict=True)]
    caixas: list[Caixa] = []
    for (px, py), texto, (ax, ay) in zip(pontos, textos, deslocamentos, strict=True):
        largura, altura = tamanho_texto(texto, FONTE_ANOMALIA, MARGEM_ANOMALIA)
        caixas.append(Caixa.centrada(px + ax, py + ay, largura, altura))

    nomes = [t.replace("<br>", " ") for t in textos]
    problemas: list[str] = []
    for a, caixa in enumerate(caixas):
        if not caixa.dentro(eixos.largura, eixos.altura):
            problemas.append(f"'{nomes[a]}' sai da área de plotagem")
        for b, (px, py) in enumerate(pontos):
            if caixa.distancia(px, py) < RAIO_MARCADOR + folga:
                problemas.append(f"'{nomes[a]}' cobre o ponto de '{nomes[b]}'")
        for b in range(a + 1, len(caixas)):
            if caixa.sobrepoe(caixas[b], folga):
                problemas.append(f"'{nomes[a]}' e '{nomes[b]}' se sobrepõem")
    for a, ((px, py), caixa) in enumerate(zip(pontos, caixas, strict=True)):
        centro = ((caixa.x0 + caixa.x1) / 2, (caixa.y0 + caixa.y1) / 2)
        for b, outra in enumerate(caixas):
            if b != a and segmento_cruza_caixa(centro, (px, py), outra):
                problemas.append(f"seta de '{nomes[a]}' atravessa '{nomes[b]}'")
    return problemas


# ─────────────────────────────────────────────────────────────────
#  Rótulos do gráfico de bolhas
# ─────────────────────────────────────────────────────────────────
def diametro_bolha(volume: float) -> float:
    """Diâmetro do marcador (px) proporcional ao volume."""
    if volume < 0:
        raise ValueError("volume: não pode ser negativo")
    return volume / ESCALA_BOLHA


def raio_bolha(volume: float) -> float:
    """Raio visível da bolha (px), incluindo metade da borda."""
    return diametro_bolha(volume) / 2 + BORDA_BOLHA / 2


def deslocamento_rotulo(
    lado: str, raio: float, texto: str, fonte: float = FONTE_REGIAO, folga: float = FOLGA_REGIAO,
) -> tuple[float, float]:
    """(dx, dy) em pixels do centro do rótulo até o centro da bolha, encostado nela.

    dy positivo = para baixo (no Plotly, use yshift = -dy).
    """
    if lado not in LADOS:
        raise ValueError(f"lado inválido: {lado}")
    if raio < 0:
        raise ValueError("raio: não pode ser negativo")
    largura, altura = tamanho_texto(texto, fonte)
    if lado == "acima":
        return 0.0, -(raio + folga + altura / 2)
    if lado == "abaixo":
        return 0.0, raio + folga + altura / 2
    if lado == "esquerda":
        return -(raio + folga + largura / 2), 0.0
    return raio + folga + largura / 2, 0.0


def conflitos_bolhas(
    eixos: Eixos,
    nomes: Sequence[str],
    xs: Sequence[float],
    ys: Sequence[float],
    volumes: Sequence[float],
    lados: Mapping[str, str],
    ref_vertical: tuple[str, float],
    ref_horizontal: tuple[str, float],
    folga: float = 2.0,
) -> list[str]:
    """Lista os problemas de leitura do gráfico de bolhas (vazia = tudo certo).

    ref_vertical = (texto, x) da linha vertical, com o texto no topo, à direita
    da linha; ref_horizontal = (texto, y) da linha horizontal, com o texto na
    borda esquerda, logo abaixo da linha (posições "top right" e "bottom left").
    """
    if not (len(nomes) == len(xs) == len(ys) == len(volumes)):
        raise ValueError("listas de tamanhos diferentes")

    centros = [eixos.px(x, y) for x, y in zip(xs, ys, strict=True)]
    raios = [raio_bolha(v) for v in volumes]
    caixas: dict[str, Caixa] = {}
    for nome, (cx, cy), raio in zip(nomes, centros, raios, strict=True):
        dx, dy = deslocamento_rotulo(lados[nome], raio, nome)
        largura, altura = tamanho_texto(nome, FONTE_REGIAO)
        caixas[nome] = Caixa.centrada(cx + dx, cy + dy, largura, altura)

    rotulo_v, x_v = ref_vertical
    rotulo_h, y_h = ref_horizontal
    linha_v, _ = eixos.px(x_v, eixos.y_min)
    _, linha_h = eixos.px(eixos.x_min, y_h)
    # Anotações das linhas: borderpad de 1 px em volta do texto.
    larg_v, alt_v = tamanho_texto(rotulo_v, FONTE_REGIAO, 1.0)
    larg_h, alt_h = tamanho_texto(rotulo_h, FONTE_REGIAO, 1.0)
    caixas[rotulo_v] = Caixa(linha_v, 0.0, linha_v + larg_v, alt_v)
    caixas[rotulo_h] = Caixa(0.0, linha_h, larg_h, linha_h + alt_h)

    problemas: list[str] = []
    chaves = list(caixas)
    for a, nome in enumerate(chaves):
        caixa = caixas[nome]
        if not caixa.dentro(eixos.largura, eixos.altura):
            problemas.append(f"'{nome}' cortado na borda")
        for regiao, (cx, cy), raio in zip(nomes, centros, raios, strict=True):
            if caixa.distancia(cx, cy) < raio + folga:
                problemas.append(f"'{nome}' cobre a bolha de '{regiao}'")
        for outro in chaves[a + 1:]:
            if caixa.sobrepoe(caixas[outro], folga):
                problemas.append(f"'{nome}' e '{outro}' se sobrepõem")
    for nome in nomes:
        caixa = caixas[nome]
        if caixa.x0 - folga <= linha_v <= caixa.x1 + folga:
            problemas.append(f"linha de {rotulo_v} cruza '{nome}'")
        if caixa.y0 - folga <= linha_h <= caixa.y1 + folga:
            problemas.append(f"linha de {rotulo_h} cruza '{nome}'")
    return problemas
