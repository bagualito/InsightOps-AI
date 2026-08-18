import pandas as pd

# ============================================================
# INSIGHTOPS AI
# 01 - ETL E TRATAMENTO DOS DADOS
# ============================================================

print("=" * 60)
print("INSIGHTOPS AI - ETL E TRATAMENTO DOS DADOS")
print("=" * 60)

# ------------------------------------------------------------
# 1. CARREGAMENTO DA BASE
# ------------------------------------------------------------

arquivo = "D:\\fiap\\InsightOpsAI\\LW-DATASET.xlsx"

df = pd.read_excel(arquivo)

print("\n[1] BASE CARREGADA COM SUCESSO")
print(f"Quantidade de registros: {len(df):,}")
print(f"Quantidade de colunas: {len(df.columns)}")

# ------------------------------------------------------------
# 2. VISUALIZAÇÃO INICIAL
# ------------------------------------------------------------

print("\n[2] PRIMEIROS REGISTROS DA BASE")
print(df.head())

# ------------------------------------------------------------
# 3. INFORMAÇÕES DAS COLUNAS
# ------------------------------------------------------------

print("\n[3] INFORMAÇÕES DA BASE")
print(df.info())

# ------------------------------------------------------------
# 4. VALORES NULOS
# ------------------------------------------------------------

print("\n[4] VALORES NULOS")

nulos = df.isnull().sum()

print(
    nulos[nulos > 0]
    .sort_values(ascending=False)
)

# ------------------------------------------------------------
# 5. CONVERSÃO DA DATA
# ------------------------------------------------------------

if "Aberto" in df.columns:

    df["Aberto"] = pd.to_datetime(
        df["Aberto"],
        errors="coerce"
    )

    print("\n[5] COLUNA 'Aberto' CONVERTIDA PARA DATA/HORA")

# ------------------------------------------------------------
# 6. REMOÇÃO DE DUPLICADOS
# ------------------------------------------------------------

registros_antes = len(df)

df = df.drop_duplicates()

registros_depois = len(df)

print("\n[6] TRATAMENTO DE DUPLICADOS")
print(f"Duplicados removidos: {registros_antes - registros_depois}")

# ------------------------------------------------------------
# 7. ORDENAÇÃO TEMPORAL
# ------------------------------------------------------------

if "Aberto" in df.columns:

    df = df.sort_values(
        by="Aberto"
    )

    print("\n[7] DADOS ORDENADOS CRONOLOGICAMENTE")

# ------------------------------------------------------------
# 8. RESULTADO FINAL
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("RESULTADO FINAL DO ETL")
print("=" * 60)

print(f"Registros finais: {len(df):,}")
print(f"Colunas finais: {len(df.columns)}")

print("\nPrimeiros registros após o tratamento:")
print(df.head())

print("\nETL CONCLUÍDO COM SUCESSO!")