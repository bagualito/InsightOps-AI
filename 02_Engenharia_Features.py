import pandas as pd

# ============================================================
# INSIGHTOPS AI
# 02 - ENGENHARIA DE FEATURES
# ============================================================

print("=" * 60)
print("INSIGHTOPS AI - ENGENHARIA DE FEATURES")
print("=" * 60)

# ------------------------------------------------------------
# 1. CARREGAMENTO DA BASE
# ------------------------------------------------------------

df = pd.read_excel("D:\\fiap\\InsightOpsAI\\LW-DATASET.xlsx")

print("\n[1] BASE CARREGADA")
print(f"Registros: {len(df):,}")

# ------------------------------------------------------------
# 2. TRATAMENTO DA DATA
# ------------------------------------------------------------

df["Aberto"] = pd.to_datetime(
    df["Aberto"],
    errors="coerce"
)

# ------------------------------------------------------------
# 3. FEATURES TEMPORAIS
# ------------------------------------------------------------

df["Ano"] = df["Aberto"].dt.year
df["Mes"] = df["Aberto"].dt.month
df["Dia"] = df["Aberto"].dt.day
df["Dia_Semana"] = df["Aberto"].dt.dayofweek
df["Hora"] = df["Aberto"].dt.hour

print("\n[2] FEATURES TEMPORAIS CRIADAS")
print("Ano")
print("Mes")
print("Dia")
print("Dia_Semana")
print("Hora")

# ------------------------------------------------------------
# 4. FINAL DE SEMANA
# ------------------------------------------------------------

df["Fim_de_Semana"] = (
    df["Dia_Semana"] >= 5
).astype(int)

# ------------------------------------------------------------
# 5. INDICADOR P2/P3
# ------------------------------------------------------------

df["Prioridade_P2_P3"] = (
    df["Prioridade"]
    .astype(str)
    .str.contains(
        "2|3",
        regex=True
    )
    .astype(int)
)

# ------------------------------------------------------------
# 6. INDICADORES DE KPI
# ------------------------------------------------------------

df["KPI_Entrou"] = (
    df["Entrou para KPI?"]
    .astype(str)
    .str.strip()
    .str.lower()
    .eq("sim")
    .astype(int)
)

df["KPI_Violado"] = (
    df["KPI Violado?"]
    .astype(str)
    .str.strip()
    .str.lower()
    .eq("sim")
    .astype(int)
)

# ------------------------------------------------------------
# 7. VOLUME DIÁRIO DE INCIDENTES
# ------------------------------------------------------------

volume_diario = (
    df.groupby(
        df["Aberto"].dt.date
    )
    .size()
    .reset_index(
        name="Incidentes_Dia"
    )
)

volume_diario["Aberto"] = pd.to_datetime(
    volume_diario["Aberto"]
)

volume_diario = volume_diario.sort_values(
    "Aberto"
)

# ------------------------------------------------------------
# 8. HISTÓRICO D-1 E D-7
# ------------------------------------------------------------

volume_diario["Incidentes_D_1"] = (
    volume_diario["Incidentes_Dia"]
    .shift(1)
)

volume_diario["Incidentes_D_7"] = (
    volume_diario["Incidentes_Dia"]
    .shift(7)
)

# ------------------------------------------------------------
# 9. MÉDIA MÓVEL DE 7 DIAS
# ------------------------------------------------------------

volume_diario["Media_Movel_7"] = (
    volume_diario["Incidentes_Dia"]
    .rolling(7)
    .mean()
)

# ------------------------------------------------------------
# 10. RESULTADO
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("FEATURES CRIADAS COM SUCESSO")
print("=" * 60)

print("\nVariáveis temporais e operacionais:")
print(
    df[
        [
            "Aberto",
            "Ano",
            "Mes",
            "Dia_Semana",
            "Hora",
            "Fim_de_Semana",
            "Prioridade_P2_P3",
            "KPI_Entrou",
            "KPI_Violado"
        ]
    ].head()
)

print("\nVariáveis para previsão:")
print(
    volume_diario[
        [
            "Aberto",
            "Incidentes_Dia",
            "Incidentes_D_1",
            "Incidentes_D_7",
            "Media_Movel_7"
        ]
    ].tail(10)
)

# ------------------------------------------------------------
# 11. EXPORTAÇÃO
# ------------------------------------------------------------

volume_diario.to_csv(
    "volume_diario_features.csv",
    index=False
)

print("\nArquivo gerado:")
print("volume_diario_features.csv")

print("\nENGENHARIA DE FEATURES CONCLUÍDA!")