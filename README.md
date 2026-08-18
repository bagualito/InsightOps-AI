# 🚀 InsightOps AI

### Inteligência Preditiva para Operações de TI

Projeto desenvolvido para o FIAP Challenge 2026 em parceria com a Locaweb.

O InsightOps AI utiliza técnicas de Ciência de Dados e Machine Learning para analisar incidentes operacionais de TI, identificar padrões e antecipar possíveis cenários de pressão operacional.

---

## 🎯 Objetivo

O objetivo do InsightOps AI é transformar dados históricos de incidentes em informações preditivas que possam apoiar a tomada de decisão das equipes de operações.

A solução busca:

- Antecipar o volume de incidentes;
- Realizar previsões D+1 e D+7;
- Identificar tendências operacionais;
- Apoiar a identificação de riscos relacionados ao OLA;
- Disponibilizar informações por meio de dashboards;
- Apoiar decisões preventivas das equipes de operação.

---

## 💡 A Solução

O InsightOps AI foi desenvolvido como uma solução analítica composta por um pipeline de dados, engenharia de features, modelos de Machine Learning e visualização dos resultados.

### Fluxo da solução

Dados Operacionais  
↓  
ETL e Tratamento  
↓  
Engenharia de Features  
↓  
Modelo Preditivo  
↓  
Previsões D+1 e D+7  
↓  
Dashboard Power BI  
↓  
Apoio à decisão operacional

---

## 🏗️ Arquitetura

A solução utiliza:

- **Python** — processamento e desenvolvimento da solução;
- **Pandas** — tratamento e manipulação dos dados;
- **NumPy** — operações numéricas;
- **Scikit-learn** — desenvolvimento dos modelos de Machine Learning;
- **Matplotlib** — visualização dos resultados;
- **Power BI** — criação dos dashboards e visualização executiva;
- **GitHub** — versionamento e organização do código.

---

## 🤖 Modelo Preditivo

O projeto utiliza modelos de **Random Forest Regressor** para realizar previsões relacionadas ao volume de incidentes.

As previsões são estruturadas em:

- **D+1:** previsão para o dia seguinte;
- **D+7:** previsão para sete dias à frente.

O modelo utiliza variáveis derivadas do histórico de incidentes, incluindo:

- Incidentes do dia anterior;
- Incidentes de sete dias anteriores;
- Médias móveis;
- Dia da semana;
- Mês.

Os modelos são avaliados utilizando métricas como:

- MAE — Mean Absolute Error;
- RMSE — Root Mean Squared Error.

---

## 📊 Dashboard

O projeto possui dashboards desenvolvidos no Power BI para apresentar os principais indicadores e resultados da análise.

### Página 1 — Visão Executiva

Apresenta uma visão geral dos incidentes operacionais e seus principais indicadores.

### Página 2 — Análise Operacional

Permite analisar tendências e distribuição dos incidentes, incluindo filtros por período e prioridade.

### Página 3 — Previsão e Risco

Apresenta os resultados relacionados às previsões, tendências futuras e indicadores de risco operacional.

---

## 📁 Estrutura do Projeto

```text
InsightOpsAI/
│
├── 01_ETL_Tratamento_Dados.py
├── 02_Engenharia_Features.py
├── 03_Modelo_Preditivo.py
├── 04_Visualizacao_Modelo.py
│
├── resultado_modelo.csv
├── volume_diario_features.csv
│
├── assets/
│   ├── Locaweb/
│   └── ...
│
├── powerbi/
│   └── dashboards
│
└── README.md
