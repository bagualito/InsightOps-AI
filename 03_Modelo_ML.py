import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ============================================================
# INSIGHTOPS AI
# 03 - MODELO PREDITIVO
# ============================================================

print("=" * 60)
print("INSIGHTOPS AI - MODELO PREDITIVO")
print("=" * 60)

# ------------------------------------------------------------
# 1. CARREGAMENTO DAS FEATURES
# ------------------------------------------------------------

df = pd.read_csv(
    "D:\\fiap\\InsightOpsAI\\volume_diario_features.csv"
)

df["Aberto"] = pd.to_datetime(
    df["Aberto"]
)

# Ordenação cronológica
df = df.sort_values("Aberto").reset_index(drop=True)

print("\n[1] BASE DE MODELAGEM CARREGADA")
print(f"Registros: {len(df):,}")
print(f"Período: {df['Aberto'].min().date()} até {df['Aberto'].max().date()}")


# ============================================================
# 2. FEATURES TEMPORAIS
# ============================================================

df["Dia_Semana"] = df["Aberto"].dt.dayofweek
df["Mes"] = df["Aberto"].dt.month

# Média móvel de 14 dias
df["Media_Movel_14"] = (
    df["Incidentes_Dia"]
    .rolling(window=14)
    .mean()
)

print("\n[2] FEATURES TEMPORAIS CRIADAS")
print("- Dia_Semana")
print("- Mes")
print("- Media_Movel_14")


# ============================================================
# 3. CRIAÇÃO DOS ALVOS D+1 E D+7
# ============================================================

# Próximo dia
df["Alvo_D1"] = (
    df["Incidentes_Dia"]
    .shift(-1)
)

# Sete dias à frente
df["Alvo_D7"] = (
    df["Incidentes_Dia"]
    .shift(-7)
)

print("\n[3] ALVOS CRIADOS")
print("- D+1 = volume de incidentes do dia seguinte")
print("- D+7 = volume de incidentes sete dias à frente")


# ============================================================
# 4. FEATURES UTILIZADAS
# ============================================================

features = [
    "Incidentes_D_1",
    "Incidentes_D_7",
    "Media_Movel_7",
    "Media_Movel_14",
    "Dia_Semana",
    "Mes"
]

print("\n[4] FEATURES UTILIZADAS")

for feature in features:
    print(f"- {feature}")


# ============================================================
# 5. PREPARAÇÃO DOS DADOS
# ============================================================

df_modelo = df.dropna(
    subset=features + ["Alvo_D1", "Alvo_D7"]
).copy()

print("\n[5] DADOS PREPARADOS")
print(f"Registros disponíveis para treinamento: {len(df_modelo):,}")


# ============================================================
# 6. DIVISÃO TEMPORAL
# ============================================================

tamanho_teste = int(
    len(df_modelo) * 0.20
)

# Garantir pelo menos 1 registro
if tamanho_teste < 1:
    tamanho_teste = 1

indice_treino = len(df_modelo) - tamanho_teste

df_treino = df_modelo.iloc[:indice_treino]
df_teste = df_modelo.iloc[indice_treino:]

X_train = df_treino[features]
X_test = df_teste[features]

y_train_d1 = df_treino["Alvo_D1"]
y_test_d1 = df_teste["Alvo_D1"]

y_train_d7 = df_treino["Alvo_D7"]
y_test_d7 = df_teste["Alvo_D7"]

print("\n[6] DIVISÃO TEMPORAL")
print(f"Treinamento: {len(X_train):,}")
print(f"Teste: {len(X_test):,}")


# ============================================================
# 7. MODELO D+1
# ============================================================

print("\n[7] TREINANDO MODELO D+1...")

modelo_d1 = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    max_depth=12,
    min_samples_leaf=2
)

modelo_d1.fit(
    X_train,
    y_train_d1
)

previsoes_d1 = modelo_d1.predict(
    X_test
)

print("Modelo D+1 treinado com sucesso!")


# ============================================================
# 8. MODELO D+7
# ============================================================

print("\n[8] TREINANDO MODELO D+7...")

modelo_d7 = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    max_depth=12,
    min_samples_leaf=2
)

modelo_d7.fit(
    X_train,
    y_train_d7
)

previsoes_d7 = modelo_d7.predict(
    X_test
)

print("Modelo D+7 treinado com sucesso!")


# ============================================================
# 9. AVALIAÇÃO D+1
# ============================================================

mae_d1 = mean_absolute_error(
    y_test_d1,
    previsoes_d1
)

rmse_d1 = np.sqrt(
    mean_squared_error(
        y_test_d1,
        previsoes_d1
    )
)

print("\n[9] AVALIAÇÃO D+1")
print(f"MAE : {mae_d1:.2f}")
print(f"RMSE: {rmse_d1:.2f}")


# ============================================================
# 10. AVALIAÇÃO D+7
# ============================================================

mae_d7 = mean_absolute_error(
    y_test_d7,
    previsoes_d7
)

rmse_d7 = np.sqrt(
    mean_squared_error(
        y_test_d7,
        previsoes_d7
    )
)

print("\n[10] AVALIAÇÃO D+7")
print(f"MAE : {mae_d7:.2f}")
print(f"RMSE: {rmse_d7:.2f}")


# ============================================================
# 11. RESULTADOS DO TESTE
# ============================================================

resultado_teste = pd.DataFrame({

    "Data": df_teste["Aberto"].values,

    "Incidentes_Reais": df_teste[
        "Incidentes_Dia"
    ].values,

    "Incidentes_Previstos_D1": previsoes_d1,

    "Incidentes_Previstos_D7": previsoes_d7

})


# ============================================================
# 12. ERROS
# ============================================================

resultado_teste["Erro_D1"] = (
    resultado_teste["Incidentes_Reais"]
    - resultado_teste["Incidentes_Previstos_D1"]
)

resultado_teste["Erro_Absoluto_D1"] = (
    resultado_teste["Erro_D1"]
    .abs()
)

resultado_teste["Erro_D7"] = (
    resultado_teste["Incidentes_Reais"]
    - resultado_teste["Incidentes_Previstos_D7"]
)

resultado_teste["Erro_Absoluto_D7"] = (
    resultado_teste["Erro_D7"]
    .abs()
)


# ============================================================
# 13. EXIBIÇÃO DOS RESULTADOS
# ============================================================

print("\n[11] PRIMEIROS RESULTADOS")

print(
    resultado_teste[
        [
            "Data",
            "Incidentes_Reais",
            "Incidentes_Previstos_D1",
            "Incidentes_Previstos_D7"
        ]
    ].head(15)
)


# ============================================================
# 14. PREVISÃO FUTURA D+1
# ============================================================

ultima_linha = df.iloc[-1:].copy()

X_futuro = ultima_linha[features]

previsao_futura_d1 = modelo_d1.predict(
    X_futuro
)[0]

previsao_futura_d7 = modelo_d7.predict(
    X_futuro
)[0]

data_ultima = df["Aberto"].max()

data_d1 = data_ultima + pd.Timedelta(days=1)

data_d7 = data_ultima + pd.Timedelta(days=7)


print("\n[12] PREVISÕES FUTURAS")

print(
    f"D+1 ({data_d1.date()}): "
    f"{previsao_futura_d1:.0f} incidentes"
)

print(
    f"D+7 ({data_d7.date()}): "
    f"{previsao_futura_d7:.0f} incidentes"
)


# ============================================================
# 15. CRIAÇÃO DAS LINHAS FUTURAS
# ============================================================

resultado_futuro = pd.DataFrame({

    "Data": [
        data_d1,
        data_d7
    ],

    "Incidentes_Reais": [
        np.nan,
        np.nan
    ],

    "Incidentes_Previstos_D1": [
        previsao_futura_d1,
        np.nan
    ],

    "Incidentes_Previstos_D7": [
        np.nan,
        previsao_futura_d7
    ],

    "Erro_D1": [
        np.nan,
        np.nan
    ],

    "Erro_Absoluto_D1": [
        np.nan,
        np.nan
    ],

    "Erro_D7": [
        np.nan,
        np.nan
    ],

    "Erro_Absoluto_D7": [
        np.nan,
        np.nan
    ]

})


# ============================================================
# 16. CONSOLIDAÇÃO DOS RESULTADOS
# ============================================================

resultado_final = pd.concat(
    [
        resultado_teste,
        resultado_futuro
    ],
    ignore_index=True
)

resultado_final = resultado_final.sort_values(
    "Data"
).reset_index(drop=True)


# ============================================================
# 17. EXPORTAÇÃO
# ============================================================

saida = r"D:\fiap\InsightOpsAI\resultado_modelo.csv"

resultado_final.to_csv(
    saida,
    index=False
)

print("\n[13] ARQUIVO GERADO")
print(saida)


# ============================================================
# 18. RESUMO FINAL
# ============================================================

print("\n" + "=" * 70)

print("RESUMO DO MODELO")

print("=" * 70)

print(
    f"MAE D+1  : {mae_d1:.2f}"
)

print(
    f"RMSE D+1 : {rmse_d1:.2f}"
)

print(
    f"MAE D+7  : {mae_d7:.2f}"
)

print(
    f"RMSE D+7 : {rmse_d7:.2f}"
)

print(
    f"\nPrevisão D+1: {previsao_futura_d1:.0f} incidentes"
)

print(
    f"Previsão D+7: {previsao_futura_d7:.0f} incidentes"
)

print(
    "\nMODELO PREDITIVO CONCLUÍDO COM SUCESSO!"
)

print("=" * 60)