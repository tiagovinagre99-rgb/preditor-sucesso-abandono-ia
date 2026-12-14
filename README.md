# Preditor de Sucesso e Abandono Académico (Tema 3)

Projeto desenvolvido no âmbito da unidade curricular **Introdução à Inteligência Artificial (ISCTE-IUL)**.

## Estrutura do Repositório
- `modelos_ml.py`: Carregamento e limpeza dos dados, pipelines de pré-processamento (`scikit-learn`), treino e validação cruzada estratificada (5 *folds*), regressão da média final e auditoria ética por subgrupos.
- `app_tema03.py`: Aplicação web interativa desenvolvida em Streamlit com simulador de risco individual, comparação de modelos e auditoria de equidade.
- `Tema03_Preditor_Sucesso_Abandono.xlsx`: Conjunto de dados sintético utilizado no estudo.
- `requirements.txt`: Dependências Python necessárias para executar o projeto.

## Como Executar Localmente
1. Instalar as dependências:
   bash
pip install -r requirements.txt
2. Iniciar a aplicação Streamlit:
   bash
streamlit run app_tema03.py
