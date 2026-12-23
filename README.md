# Painel de Indicadores Logísticos

> **Dados simulados: os números deste painel são gerados por código para demonstração e não representam nenhuma empresa.**

![Topo do Painel de Indicadores Logísticos, com o aviso de dados simulados, a faixa de status e os cartões de indicadores](docs/painel.png)

Painel de página única em Streamlit com indicadores de logística e controle estatístico de processo. Ele mostra KPIs de expedição, estoque e transportadoras em um tema escuro pensado para funcionar bem no celular.

Todos os dados são gerados por código com semente fixa (`np.random.RandomState(2025)`, a mesma sequência de `np.random.seed(2025)`). Não há conexão com banco de dados, planilha, API ou sistema nenhum. As datas acompanham o dia em que o app é aberto, mas os valores são sempre os mesmos.

## Como rodar

```bash
pip install -r requirements.txt
streamlit run app.py
```

Testes:

```bash
pip install pytest
pytest
```

## Estrutura

```
dashboard-kpis-logistica/
├── docs/
│   └── painel.png        # Print do topo do painel
├── app.py                # Painel (interface e gráficos)
├── calculos.py           # Funções puras de cálculo (Ppk, controle, previsão, MAD)
├── rotulos.py            # Posição dos rótulos dos gráficos, em pixels
├── tests/
│   └── test_calculos.py  # Testes dos cálculos estatísticos
├── requirements.txt      # Dependências do painel
├── .gitignore
└── README.md
```

## Métodos estatísticos

**Ppk inferior (capacidade).** O OTIF é "quanto maior, melhor" e só tem limite inferior de especificação (LIE = 90%). Por isso o painel usa um índice unilateral:

Ppk inferior = (média - 90) / (3 × desvio padrão amostral)

calculado sobre os 90 dias, com desvio amostral (ddof = 1). Leitura: ≥ 1,33 capaz (verde), entre 1,00 e 1,33 marginal (âmbar), < 1,00 não capaz (vermelho). É um índice de desempenho (Ppk), pois usa o desvio total do período, e não só a variação de curto prazo.

**Gráfico de controle de valores individuais.** A série tem tendência e padrão semanal, que inflariam um desvio padrão simples. Por isso o OTIF é modelado como tendência linear + efeito do dia da semana (6 variáveis indicadoras, a partir de `day_of_week`), ajustado por mínimos quadrados nos 90 dias. Os limites vêm dos resíduos desse modelo:

- sigma = média das amplitudes móveis dos resíduos (pares de dias consecutivos, todos os 89 pares) / 1,128
- linha central(t) = valor ajustado pelo modelo (varia no tempo)
- LSC(t) = min(ajustado(t) + 3σ, 100%), pois o OTIF não passa de 100%
- LIC(t) = ajustado(t) - 3σ

**Previsão de 14 dias (ilustrativa).** Mesmo modelo (tendência + dia da semana), com faixa de previsão de 95% para uma nova observação:

ŷ ± t(0,975; n - p) · s · √(1 + x0' (X'X)⁻¹ x0)

onde n = 90, p = 8 parâmetros e s é o erro padrão residual. Previsão e faixa são limitadas a no máximo 100% (e no mínimo 0%). A linha prevista sai do último ponto observado. É só uma extrapolação ilustrativa da tendência, não um modelo de previsão validado.

**Anomalias.** Z-score robusto: 0,6745 · (x - mediana) / MAD, com |Z| > 2,5 marcado como anomalia. O gráfico anota apenas os pontos que essa detecção acusou: se o ponto tiver um rótulo simulado, o rótulo aparece; se não tiver, aparece "Anomalia (MAD)". Rótulo simulado de ponto não detectado não é exibido. As etiquetas alternam abaixo e acima do ponto, com seta vertical, e rótulos longos vão em duas linhas; assim nenhuma etiqueta cobre outra nem é atravessada por seta, inclusive no celular.

**Legenda do gráfico de controle.** São 6 itens curtos, 3 por linha, para caber em até 2 linhas no celular:

- Lim. ±3σ: LSC e LIC, ±3σ pela amplitude móvel dos resíduos
- Central: linha central (tendência + dia da semana)
- Meta 95%: meta de OTIF
- Tend. SG: suavização Savitzky-Golay (janela 7, grau 2)
- OTIF: série diária observada
- Prev. 14d: previsão ilustrativa de 14 dias (linha) com a faixa de previsão de 95% (área âmbar); os dois ficam no mesmo item da legenda

**Cores dos cartões de OTIF.** Os cartões "OTIF (90d)" e "OTIF semana" usam a mesma regra, com a meta de 95% e o limite inferior de especificação de 90%:

| Faixa | Cor |
|---|---|
| OTIF ≥ 95% (atinge a meta) | verde |
| 90% ≤ OTIF < 95% (abaixo da meta, acima do limite inferior) | âmbar |
| OTIF < 90% (abaixo do limite inferior de especificação) | vermelho |

Os demais cartões seguem regras próprias: o Fill Rate (97,8%, valor fixo) fica verde por estar acima de 95%; anomalias e linhas críticas ficam vermelhas quando há ao menos uma e verdes quando não há; o lead time usa a cor de destaque, sem faixa; o Ppk inferior segue a leitura acima.

**Números no padrão pt-BR.** Cartões, eixos, tabela, faixa de status, etiquetas e hover usam vírgula decimal e ponto de milhar (por exemplo 92,9%, 0,40 e 15.000). Nos gráficos, isso vem de `separators: ",."` no layout do Plotly.

## Indicadores

- OTIF diário, média de 90 dias e média da última semana
- Fill Rate, lead time da frota própria e de uma transportadora de referência
- Gráfico de controle de valores individuais (limites pela amplitude móvel dos resíduos, após retirar tendência e dia da semana; LSC limitado a 100%) e meta de 95%
- Detecção de anomalias por Z-score robusto (MAD) e suavização Savitzky-Golay
- Previsão ilustrativa de 14 dias (tendência + dia da semana) com faixa de previsão de 95%
- Ppk inferior (limite inferior 90%, desvio amostral)
- Coeficiente de variação móvel de 7 dias
- Pareto das causas de atraso
- Boxplot de lead time por transportadora (Transportadora A, B, C e Própria)
- Estoque por linha de produto (Linha A a E) com score de risco de ruptura
- Heatmap de eficiência produtiva por turno
- Correlação entre custo de frete e ocupação de veículos (últimas 24 semanas)
- Distribuição do OTIF com KDE
- Nível de serviço vs prazo médio por região
- Pedidos atrasados vs devolvidos nos últimos 21 dias

## Limitações

- Tudo é simulado: séries, anomalias e rótulos das anomalias são definidos no código.
- Alguns indicadores são valores fixos escritos no código, não calculados: Fill Rate de 97,8% (com variação de +0,5 m/m), as frequências das causas de atraso do Pareto e o nível de serviço, prazo e volume por região.
- A meta de produção (25.000 un/turno), os limites de estoque e o limite inferior de especificação do OTIF (90%) também são valores definidos por mim para a demonstração.
- A previsão de 14 dias é ilustrativa: extrapola uma tendência linear e o padrão semanal, sem validação fora da amostra; a faixa de 95% supõe resíduos independentes e aproximadamente normais.
- Os limites do gráfico de controle supõem resíduos aproximadamente independentes. Se houver autocorrelação restante, a amplitude móvel subestima ou superestima a variação e os limites ficam estreitos ou largos demais.
- O modelo é ajustado com todos os 90 dias, inclusive os dias com anomalia, que puxam um pouco a linha central e o sigma.
- O horário no cabeçalho é apenas o relógio do servidor no momento em que a página é carregada.
