import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# INSIGHTOPS AI
# 04 - PREVISÃO D+1 / D+7 + RISCO + INSIGHTS
# ============================================================

print("=" * 75)
print("INSIGHTOPS AI - CÓDIGO 04")
print("PREVISÃO DE INCIDENTES + RISCO OPERACIONAL")
print("=" * 75)


# ============================================================
# 1. CONFIGURAÇÕES
# ============================================================

CAMINHO_DADOS = r"D:\fiap\InsightOpsAI\volume_diario_features.csv"

CAMINHO_PREVISOES = (
    r"D:\fiap\InsightOpsAI\previsoes_operacionais.csv"
)

CAMINHO_INSIGHTS = (
    r"D:\fiap\InsightOpsAI\insights_operacionais.csv"
)


# Quantidade de dias recentes utilizados para o treinamento.
#
# Isso é importante porque seu histórico apresenta uma mudança
# muito grande de comportamento ao longo do tempo.
#
# Em vez de treinar igualmente com dados de 2023, 2024 e 2025,
# damos prioridade ao comportamento mais recente.
#
JANELA_TREINAMENTO = 180


# Quantidade de dias recentes utilizados para calcular
# o risco operacional.
JANELA_RISCO = 90


# ============================================================
# 2. CARREGAMENTO DOS DADOS
# ============================================================

print("\n[1/10] Carregando dados...")

try:

    df = pd.read_csv(
        CAMINHO_DADOS
    )

except FileNotFoundError:

    print("\nERRO:")
    print(
        "O arquivo volume_diario_features.csv "
        "não foi encontrado."
    )

    print(
        f"\nCaminho esperado:\n{CAMINHO_DADOS}"
    )

    raise


print(
    f"Registros carregados: {len(df)}"
)


# ============================================================
# 3. IDENTIFICAÇÃO DAS COLUNAS
# ============================================================

print("\n[2/10] Verificando estrutura dos dados...")


# ------------------------------------------------------------
# DATA
# ------------------------------------------------------------

if "Aberto" in df.columns:

    coluna_data = "Aberto"

elif "Data" in df.columns:

    coluna_data = "Data"

else:

    raise ValueError(
        "Não encontrei a coluna de data. "
        "Esperado: 'Aberto' ou 'Data'."
    )


# ------------------------------------------------------------
# TARGET
# ------------------------------------------------------------

if "Incidentes_Dia" in df.columns:

    coluna_target = "Incidentes_Dia"

elif "Incidentes" in df.columns:

    coluna_target = "Incidentes"

else:

    raise ValueError(
        "Não encontrei a coluna de incidentes. "
        "Esperado: 'Incidentes_Dia' ou 'Incidentes'."
    )


# ============================================================
# 4. TRATAMENTO DOS DADOS
# ============================================================

print("\n[3/10] Tratando dados...")


df[coluna_data] = pd.to_datetime(
    df[coluna_data],
    errors="coerce"
)


df[coluna_target] = pd.to_numeric(
    df[coluna_target],
    errors="coerce"
)


df = df.dropna(
    subset=[
        coluna_data,
        coluna_target
    ]
)


df = df.sort_values(
    coluna_data
).reset_index(
    drop=True
)


# Incidentes não podem ser negativos.
df[coluna_target] = df[coluna_target].clip(
    lower=0
)


# ------------------------------------------------------------
# Garantir uma observação diária
# ------------------------------------------------------------

df_diario = (
    df.groupby(
        df[coluna_data].dt.normalize()
    )[coluna_target]
    .sum()
    .reset_index()
)


df_diario.columns = [
    "Data",
    "Incidentes"
]


df_diario = df_diario.sort_values(
    "Data"
).reset_index(
    drop=True
)


print(
    f"Período: "
    f"{df_diario['Data'].min().strftime('%d/%m/%Y')}"
    f" até "
    f"{df_diario['Data'].max().strftime('%d/%m/%Y')}"
)


print(
    f"Total de dias: {len(df_diario)}"
)


# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================

print("\n[4/10] Criando features...")


dados = df_diario.copy()


# ------------------------------------------------------------
# Defasagens
# ------------------------------------------------------------

dados["Lag_1"] = (
    dados["Incidentes"].shift(1)
)


dados["Lag_2"] = (
    dados["Incidentes"].shift(2)
)


dados["Lag_3"] = (
    dados["Incidentes"].shift(3)
)


dados["Lag_7"] = (
    dados["Incidentes"].shift(7)
)


dados["Lag_14"] = (
    dados["Incidentes"].shift(14)
)


dados["Lag_21"] = (
    dados["Incidentes"].shift(21)
)


dados["Lag_28"] = (
    dados["Incidentes"].shift(28)
)


# ------------------------------------------------------------
# Médias móveis
# ------------------------------------------------------------

dados["Media_Movel_7"] = (
    dados["Incidentes"]
    .shift(1)
    .rolling(7)
    .mean()
)


dados["Media_Movel_14"] = (
    dados["Incidentes"]
    .shift(1)
    .rolling(14)
    .mean()
)


dados["Media_Movel_30"] = (
    dados["Incidentes"]
    .shift(1)
    .rolling(30)
    .mean()
)


# ------------------------------------------------------------
# Desvio padrão recente
# ------------------------------------------------------------

dados["Desvio_7"] = (
    dados["Incidentes"]
    .shift(1)
    .rolling(7)
    .std()
)


dados["Desvio_14"] = (
    dados["Incidentes"]
    .shift(1)
    .rolling(14)
    .std()
)


# ------------------------------------------------------------
# Tendência
# ------------------------------------------------------------

dados["Tendencia_7"] = (
    dados["Media_Movel_7"]
    -
    dados["Media_Movel_14"]
)


dados["Tendencia_30"] = (
    dados["Media_Movel_14"]
    -
    dados["Media_Movel_30"]
)


# ------------------------------------------------------------
# Dia da semana
# ------------------------------------------------------------

dados["Dia_Semana"] = (
    dados["Data"].dt.dayofweek
)


# ------------------------------------------------------------
# Fim de semana
# ------------------------------------------------------------

dados["Fim_de_Semana"] = (
    dados["Dia_Semana"] >= 5
).astype(int)


# ============================================================
# 6. REMOÇÃO DE VALORES NULOS
# ============================================================

dados_modelo = dados.dropna().copy()


print(
    f"Registros disponíveis para modelo: "
    f"{len(dados_modelo)}"
)


if len(dados_modelo) < 60:

    raise ValueError(
        "Poucos registros disponíveis para treinamento."
    )


# ============================================================
# 7. FEATURES DO MODELO
# ============================================================

features = [

    "Lag_1",
    "Lag_2",
    "Lag_3",

    "Lag_7",
    "Lag_14",
    "Lag_21",
    "Lag_28",

    "Media_Movel_7",
    "Media_Movel_14",
    "Media_Movel_30",

    "Desvio_7",
    "Desvio_14",

    "Tendencia_7",
    "Tendencia_30",

    "Dia_Semana",
    "Fim_de_Semana"

]


alvo = "Incidentes"


# ============================================================
# 8. JANELA RECENTE DE TREINAMENTO
# ============================================================

print("\n[5/10] Selecionando período recente...")


if len(dados_modelo) > JANELA_TREINAMENTO:

    dados_treino = (
        dados_modelo
        .tail(JANELA_TREINAMENTO)
        .copy()
    )

else:

    dados_treino = dados_modelo.copy()


print(
    f"Registros usados no treinamento: "
    f"{len(dados_treino)}"
)


print(
    f"Treinamento de "
    f"{dados_treino['Data'].min().strftime('%d/%m/%Y')}"
    f" até "
    f"{dados_treino['Data'].max().strftime('%d/%m/%Y')}"
)


X = dados_treino[features]

y = dados_treino[alvo]


# ============================================================
# 9. VALIDAÇÃO TEMPORAL
# ============================================================

print("\n[6/10] Validando modelo...")


tamanho_treino = int(
    len(dados_treino) * 0.80
)


X_treino = X.iloc[
    :tamanho_treino
]


X_teste = X.iloc[
    tamanho_treino:
]


y_treino = y.iloc[
    :tamanho_treino
]


y_teste = y.iloc[
    tamanho_treino:
]


# ============================================================
# 10. RANDOM FOREST
# ============================================================

modelo_validacao = RandomForestRegressor(

    n_estimators=500,

    random_state=42,

    n_jobs=-1,

    min_samples_leaf=2,

    max_features="sqrt"

)


modelo_validacao.fit(
    X_treino,
    y_treino
)


previsoes_teste = (
    modelo_validacao
    .predict(X_teste)
)


previsoes_teste = np.maximum(
    previsoes_teste,
    0
)


mae = mean_absolute_error(
    y_teste,
    previsoes_teste
)


rmse = np.sqrt(
    mean_squared_error(
        y_teste,
        previsoes_teste
    )
)


print("\n" + "-" * 60)
print("AVALIAÇÃO DO MODELO")
print("-" * 60)

print(
    f"MAE :  {mae:.2f}"
)

print(
    f"RMSE:  {rmse:.2f}"
)


# ============================================================
# 11. TREINAMENTO FINAL
# ============================================================

print("\n[7/10] Treinando modelo final...")


modelo = RandomForestRegressor(

    n_estimators=500,

    random_state=42,

    n_jobs=-1,

    min_samples_leaf=2,

    max_features="sqrt"

)


modelo.fit(
    X,
    y
)


# ============================================================
# 12. FUNÇÃO PARA CRIAR FEATURES FUTURAS
# ============================================================

def criar_features_futuras(
    historico,
    data_futura
):

    serie = pd.Series(
        historico,
        dtype=float
    )

    tamanho = len(serie)


    # --------------------------------------------------------
    # Lags
    # --------------------------------------------------------

    lag_1 = (
        serie.iloc[-1]
    )

    lag_2 = (
        serie.iloc[-2]
        if tamanho >= 2
        else lag_1
    )

    lag_3 = (
        serie.iloc[-3]
        if tamanho >= 3
        else lag_1
    )

    lag_7 = (
        serie.iloc[-7]
        if tamanho >= 7
        else lag_1
    )

    lag_14 = (
        serie.iloc[-14]
        if tamanho >= 14
        else lag_7
    )

    lag_21 = (
        serie.iloc[-21]
        if tamanho >= 21
        else lag_14
    )

    lag_28 = (
        serie.iloc[-28]
        if tamanho >= 28
        else lag_21
    )


    # --------------------------------------------------------
    # Médias móveis
    # --------------------------------------------------------

    media_7 = (
        serie.tail(7).mean()
    )

    media_14 = (
        serie.tail(14).mean()
    )

    media_30 = (
        serie.tail(30).mean()
    )


    # --------------------------------------------------------
    # Desvios
    # --------------------------------------------------------

    desvio_7 = (
        serie.tail(7).std()
    )

    desvio_14 = (
        serie.tail(14).std()
    )


    if pd.isna(desvio_7):

        desvio_7 = 0


    if pd.isna(desvio_14):

        desvio_14 = 0


    # --------------------------------------------------------
    # Tendência
    # --------------------------------------------------------

    tendencia_7 = (
        media_7 - media_14
    )

    tendencia_30 = (
        media_14 - media_30
    )


    # --------------------------------------------------------
    # Calendário
    # --------------------------------------------------------

    dia_semana = (
        pd.Timestamp(data_futura)
        .dayofweek
    )


    fim_de_semana = int(
        dia_semana >= 5
    )


    return pd.DataFrame(
        [[

            lag_1,
            lag_2,
            lag_3,

            lag_7,
            lag_14,
            lag_21,
            lag_28,

            media_7,
            media_14,
            media_30,

            desvio_7,
            desvio_14,

            tendencia_7,
            tendencia_30,

            dia_semana,
            fim_de_semana

        ]],
        columns=features
    )


# ============================================================
# 13. PREVISÃO D+1
# ============================================================

print("\n[8/10] Calculando D+1 e D+7...")


historico = (
    dados["Incidentes"]
    .dropna()
    .astype(float)
    .tolist()
)


ultima_data = (
    dados["Data"]
    .iloc[-1]
)


data_d1 = (
    ultima_data
    + pd.Timedelta(days=1)
)


data_d7 = (
    ultima_data
    + pd.Timedelta(days=7)
)


# ------------------------------------------------------------
# D+1
# ------------------------------------------------------------

entrada_d1 = criar_features_futuras(
    historico,
    data_d1
)


previsao_d1 = float(
    modelo.predict(
        entrada_d1
    )[0]
)


previsao_d1 = max(
    0,
    previsao_d1
)


# ============================================================
# 14. PREVISÃO D+7
# ============================================================

historico_d7 = historico.copy()

previsoes_intermediarias = []


for passo in range(1, 8):

    data_futura = (
        ultima_data
        + pd.Timedelta(
            days=passo
        )
    )


    entrada = criar_features_futuras(
        historico_d7,
        data_futura
    )


    previsao = float(
        modelo.predict(
            entrada
        )[0]
    )


    previsao = max(
        0,
        previsao
    )


    previsoes_intermediarias.append(
        previsao
    )


    historico_d7.append(
        previsao
    )


previsao_d7 = (
    previsoes_intermediarias[-1]
)


# ============================================================
# 15. BASE RECENTE PARA RISCO
# ============================================================

print("\n[9/10] Calculando risco operacional...")


dados_risco = (
    dados
    .tail(JANELA_RISCO)
    .copy()
)


media_recente = float(
    dados_risco["Incidentes"].mean()
)


mediana_recente = float(
    dados_risco["Incidentes"].median()
)


desvio_recente = float(
    dados_risco["Incidentes"].std()
)


q75 = float(
    dados_risco["Incidentes"].quantile(0.75)
)


q90 = float(
    dados_risco["Incidentes"].quantile(0.90)
)


q95 = float(
    dados_risco["Incidentes"].quantile(0.95)
)


# ============================================================
# 16. RISCO OPERACIONAL
# ============================================================

def classificar_risco(
    previsao,
    q75,
    q90
):

    if previsao >= q90:

        return "ALTO"

    elif previsao >= q75:

        return "MÉDIO"

    else:

        return "BAIXO"


risco_d1 = classificar_risco(
    previsao_d1,
    q75,
    q90
)


risco_d7 = classificar_risco(
    previsao_d7,
    q75,
    q90
)


# ============================================================
# 17. VARIAÇÃO SOBRE A MÉDIA RECENTE
# ============================================================

if media_recente > 0:

    variacao_d1 = (
        (
            previsao_d1
            - media_recente
        )
        /
        media_recente
    ) * 100


    variacao_d7 = (
        (
            previsao_d7
            - media_recente
        )
        /
        media_recente
    ) * 100

else:

    variacao_d1 = 0

    variacao_d7 = 0


# ============================================================
# 18. TENDÊNCIA ATUAL
# ============================================================

media_7_atual = float(
    dados["Incidentes"]
    .tail(7)
    .mean()
)


media_30_atual = float(
    dados["Incidentes"]
    .tail(30)
    .mean()
)


if media_30_atual > 0:

    tendencia_percentual = (
        (
            media_7_atual
            - media_30_atual
        )
        /
        media_30_atual
    ) * 100

else:

    tendencia_percentual = 0


# ============================================================
# 19. GERAÇÃO DOS INSIGHTS
# ============================================================

insights = []


# ------------------------------------------------------------
# INSIGHT D+1
# ------------------------------------------------------------

if risco_d1 == "ALTO":

    texto_d1 = (
        "ALERTA OPERACIONAL: a previsão para D+1 "
        "está acima do percentil 90 do volume recente. "
        "Recomenda-se reforçar capacidade operacional, "
        "monitoramento e priorização de incidentes."
    )


elif risco_d1 == "MÉDIO":

    texto_d1 = (
        "ATENÇÃO OPERACIONAL: a previsão para D+1 "
        "está acima do comportamento típico recente. "
        "Recomenda-se acompanhamento próximo da operação."
    )


else:

    texto_d1 = (
        "CENÁRIO ESTÁVEL: a previsão para D+1 "
        "está dentro da faixa observada no histórico recente."
    )


insights.append({

    "Data": data_d1,

    "Horizonte": "D+1",

    "Previsao_Incidentes": round(
        previsao_d1,
        2
    ),

    "Media_Recente": round(
        media_recente,
        2
    ),

    "Variacao_Percentual": round(
        variacao_d1,
        2
    ),

    "Risco": risco_d1,

    "Insight": texto_d1

})


# ------------------------------------------------------------
# INSIGHT D+7
# ------------------------------------------------------------

if risco_d7 == "ALTO":

    texto_d7 = (
        "ALERTA DE PLANEJAMENTO: a previsão para D+7 "
        "está acima do percentil 90 do volume recente. "
        "Recomenda-se planejamento antecipado de capacidade, "
        "recursos e monitoramento."
    )


elif risco_d7 == "MÉDIO":

    texto_d7 = (
        "ATENÇÃO DE PLANEJAMENTO: a previsão para D+7 "
        "indica possível aumento de pressão operacional. "
        "Recomenda-se acompanhar a tendência e preparar "
        "recursos adicionais caso o crescimento persista."
    )


else:

    texto_d7 = (
        "CENÁRIO ESTÁVEL: a previsão para D+7 "
        "permanece dentro da faixa esperada considerando "
        "o comportamento recente."
    )


insights.append({

    "Data": data_d7,

    "Horizonte": "D+7",

    "Previsao_Incidentes": round(
        previsao_d7,
        2
    ),

    "Media_Recente": round(
        media_recente,
        2
    ),

    "Variacao_Percentual": round(
        variacao_d7,
        2
    ),

    "Risco": risco_d7,

    "Insight": texto_d7

})


# ============================================================
# 20. INSIGHT DE TENDÊNCIA
# ============================================================

if tendencia_percentual >= 20:

    insight_tendencia = (
        "TENDÊNCIA DE ALTA: a média dos últimos 7 dias "
        "está pelo menos 20% acima da média dos últimos "
        "30 dias. O cenário indica aumento recente "
        "da pressão operacional."
    )


elif tendencia_percentual <= -20:

    insight_tendencia = (
        "TENDÊNCIA DE QUEDA: a média dos últimos 7 dias "
        "está pelo menos 20% abaixo da média dos últimos "
        "30 dias. O volume recente apresenta redução."
    )


else:

    insight_tendencia = (
        "TENDÊNCIA ESTÁVEL: a diferença entre as médias "
        "dos últimos 7 e 30 dias permanece dentro de "
        "uma variação de 20%."
    )


insights.append({

    "Data": ultima_data,

    "Horizonte": "TENDÊNCIA",

    "Previsao_Incidentes": round(
        media_7_atual,
        2
    ),

    "Media_Recente": round(
        media_30_atual,
        2
    ),

    "Variacao_Percentual": round(
        tendencia_percentual,
        2
    ),

    "Risco": "INFORMATIVO",

    "Insight": insight_tendencia

})


# ============================================================
# 21. DATAFRAME DE PREVISÕES
# ============================================================

df_previsoes = pd.DataFrame({

    "Data": [

        data_d1,

        data_d7

    ],

    "Horizonte": [

        "D+1",

        "D+7"

    ],

    "Incidentes_Previstos": [

        round(
            previsao_d1,
            2
        ),

        round(
            previsao_d7,
            2
        )

    ],

    "Media_7_Dias": [

        round(
            media_7_atual,
            2
        ),

        round(
            media_7_atual,
            2
        )

    ],

    "Media_30_Dias": [

        round(
            media_30_atual,
            2
        ),

        round(
            media_30_atual,
            2
        )

    ],

    "Media_90_Dias": [

        round(
            media_recente,
            2
        ),

        round(
            media_recente,
            2
        )

    ],

    "Variacao_vs_Media_90d_%": [

        round(
            variacao_d1,
            2
        ),

        round(
            variacao_d7,
            2
        )

    ],

    "Risco_Operacional": [

        risco_d1,

        risco_d7

    ],

    "MAE_Modelo": [

        round(
            mae,
            2
        ),

        round(
            mae,
            2
        )

    ],

    "RMSE_Modelo": [

        round(
            rmse,
            2
        ),

        round(
            rmse,
            2
        )

    ]

})


# ============================================================
# 22. SALVAR RESULTADOS
# ============================================================

print("\n[10/10] Salvando resultados...")


df_previsoes.to_csv(

    CAMINHO_PREVISOES,

    index=False,

    encoding="utf-8-sig"

)


df_insights = pd.DataFrame(
    insights
)


df_insights.to_csv(

    CAMINHO_INSIGHTS,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 23. RESULTADOS NO TERMINAL
# ============================================================

print("\n")
print("=" * 75)
print("RESULTADOS DO INSIGHTOPS AI")
print("=" * 75)


print(
    f"\nÚltima data disponível:"
    f" {ultima_data.strftime('%d/%m/%Y')}"
)


print(
    f"\nMédia últimos 7 dias:"
    f" {media_7_atual:.2f}"
)


print(
    f"Média últimos 30 dias:"
    f" {media_30_atual:.2f}"
)


print(
    f"Média últimos 90 dias:"
    f" {media_recente:.2f}"
)


print(
    f"Tendência 7d vs 30d:"
    f" {tendencia_percentual:+.2f}%"
)


print("\n" + "-" * 75)
print("PREVISÃO D+1")
print("-" * 75)


print(
    f"Data: {data_d1.strftime('%d/%m/%Y')}"
)


print(
    f"Incidentes previstos: "
    f"{previsao_d1:.2f}"
)


print(
    f"Variação vs média 90d: "
    f"{variacao_d1:+.2f}%"
)


print(
    f"Risco operacional: "
    f"{risco_d1}"
)


print("\n" + "-" * 75)
print("PREVISÃO D+7")
print("-" * 75)


print(
    f"Data: {data_d7.strftime('%d/%m/%Y')}"
)


print(
    f"Incidentes previstos: "
    f"{previsao_d7:.2f}"
)


print(
    f"Variação vs média 90d: "
    f"{variacao_d7:+.2f}%"
)


print(
    f"Risco operacional: "
    f"{risco_d7}"
)


print("\n" + "=" * 75)
print("INSIGHTS OPERACIONAIS")
print("=" * 75)


for insight in insights:

    print(
        f"\n[{insight['Horizonte']}]"
    )

    print(
        insight["Insight"]
    )


# ============================================================
# 24. GRÁFICO PRINCIPAL
# ============================================================

print("\nGerando gráfico...")


plt.figure(
    figsize=(15, 7)
)


# ------------------------------------------------------------
# Histórico
# ------------------------------------------------------------

plt.plot(

    dados["Data"],

    dados["Incidentes"],

    label="Incidentes Reais"

)


# ------------------------------------------------------------
# Média recente - 30 dias
# ------------------------------------------------------------

plt.axhline(

    y=media_30_atual,

    linestyle="--",

    label="Média Últimos 30 Dias"

)


# ------------------------------------------------------------
# Média recente - 90 dias
# ------------------------------------------------------------

plt.axhline(

    y=media_recente,

    linestyle=":",

    label="Média Últimos 90 Dias"

)


# ------------------------------------------------------------
# Previsão D+1
# ------------------------------------------------------------

plt.scatter(

    [data_d1],

    [previsao_d1],

    s=120,

    label="Previsão D+1"

)


# ------------------------------------------------------------
# Previsão D+7
# ------------------------------------------------------------

plt.scatter(

    [data_d7],

    [previsao_d7],

    s=120,

    label="Previsão D+7"

)


# ------------------------------------------------------------
# Linha ligando previsão D+1 até D+7
# ------------------------------------------------------------

plt.plot(

    [data_d1, data_d7],

    [previsao_d1, previsao_d7],

    linestyle="--",

    label="Tendência da Previsão"

)


plt.title(

    "InsightOps AI - Histórico e Previsões de Incidentes"

)


plt.xlabel(

    "Data"

)


plt.ylabel(

    "Quantidade de Incidentes"

)


plt.legend()


plt.grid(

    alpha=0.3

)


plt.tight_layout()


plt.show()


# ============================================================
# 25. GRÁFICO FOCADO NO PERÍODO RECENTE
# ============================================================

plt.figure(

    figsize=(15, 7)

)


dados_recentes = dados.tail(120)


plt.plot(

    dados_recentes["Data"],

    dados_recentes["Incidentes"],

    label="Incidentes Reais"

)


plt.axhline(

    y=q75,

    linestyle="--",

    label="Limite de Risco Médio (P75)"

)


plt.axhline(

    y=q90,

    linestyle="--",

    label="Limite de Risco Alto (P90)"

)


plt.scatter(

    [data_d1],

    [previsao_d1],

    s=120,

    label=f"D+1 ({risco_d1})"

)


plt.scatter(

    [data_d7],

    [previsao_d7],

    s=120,

    label=f"D+7 ({risco_d7})"

)


plt.plot(

    [data_d1, data_d7],

    [previsao_d1, previsao_d7],

    linestyle="--"

)


plt.title(

    "InsightOps AI - Comportamento Recente e Previsões"

)


plt.xlabel(

    "Data"

)


plt.ylabel(

    "Quantidade de Incidentes"

)


plt.legend()


plt.grid(

    alpha=0.3

)


plt.tight_layout()


plt.show()


# ============================================================
# 26. RESUMO FINAL
# ============================================================

print("\n")
print("=" * 75)
print("PROCESSAMENTO CONCLUÍDO COM SUCESSO")
print("=" * 75)


print(
    "\nArquivos gerados:"
)


print(
    f"\n1. {CAMINHO_PREVISOES}"
)


print(
    f"\n2. {CAMINHO_INSIGHTS}"
)


print("\n")
print(
    "O Código 04 agora considera o comportamento "
    "recente dos incidentes."
)


print(
    "\nPrevisões:"
)


print(
    f"D+1 = {previsao_d1:.2f} incidentes "
    f"| Risco: {risco_d1}"
)


print(
    f"D+7 = {previsao_d7:.2f} incidentes "
    f"| Risco: {risco_d7}"
)


print("\n")
print("=" * 75)