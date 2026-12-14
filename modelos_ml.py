import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score, precision_score
import warnings
warnings.filterwarnings('ignore')

class PreditorSucessoAbandono:
    """
    Pipeline completo de Machine Learning para o Tema 3 (Preditor de Sucesso e Abandono Académico).
    Implementa:
    1. Limpeza e correção de idades anómalas
    2. Imputação e transformação de variáveis ordinais/nominais/numéricas
    3. Treino de Classificadores (Regressão Logística e Random Forest)
    4. Comparação: Modelo de Ingresso vs. Modelo com 1.º Semestre
    5. Auditoria Ética de Vieses (Fairness por subgrupos)
    """

    def __init__(self, excel_path="Tema03_Preditor_Sucesso_Abandono.xlsx"):
        self.excel_path = excel_path
        self.carregar_e_limpar_dados()
        self.preparar_conjuntos()

    def carregar_e_limpar_dados(self):
        """Carrega e trata valores omissos e anomalias de registo."""
        self.df_raw = pd.read_excel(self.excel_path, sheet_name="Estudantes")
        self.df = self.df_raw.copy()

        # 1. Correção das 4 idades implausíveis (erros tipográficos ou outliers extremos como <17 ou >65)
        # Substitui-se pela mediana dos restantes estudantes
        mediana_idade = self.df[(self.df['idade_ingresso'] >= 17) & (self.df['idade_ingresso'] <= 65)]['idade_ingresso'].median()
        self.df.loc[(self.df['idade_ingresso'] < 17) | (self.df['idade_ingresso'] > 65), 'idade_ingresso'] = mediana_idade

        # 2. Definição do target para classificação: Abandono (1) vs Não Abandono / Retenção / Sucesso (0) ou Multiclasse
        # No contexto de intervenção precoce institucional, o foco primordial é prever a classe 'Abandono'
        self.df['alvo_abandono'] = (self.df['situacao_final'] == 'Abandono').astype(int)

    def preparar_conjuntos(self):
        """Separa as variáveis disponíveis no momento da Matrícula (Ingresso) vs após o 1.º Semestre."""
        self.vars_ingresso = [
            'genero', 'idade_ingresso', 'nacionalidade', 'estado_civil', 'curso', 'regime',
            'contingente_maiores23', 'escolaridade_mae', 'escolaridade_pai', 'profissao_mae', 'profissao_pai',
            'trabalhador_estudante', 'bolseiro', 'deslocado', 'distancia_residencia_km',
            'nota_secundario', 'nota_acesso', 'propinas_em_dia', 'devedor', 'horas_estudo_semana',
            'taxa_desemprego_regional', 'crescimento_pib'
        ]

        self.vars_semestre1 = self.vars_ingresso + [
            'assiduidade_pct', 'ects_inscritos_s1', 'ects_aprovados_s1', 'media_s1'
        ]

    def _criar_preprocessor(self, features):
        """Cria o pipeline de pré-processamento do scikit-learn."""
        num_cols = [c for c in features if self.df[c].dtype in ['int64', 'float64'] and 'escolaridade' not in c]
        cat_cols = [c for c in features if self.df[c].dtype == 'object' and c not in ['id_estudante', 'situacao_final']]
        ord_cols = [c for c in features if 'escolaridade' in c]

        num_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        ord_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
        ])

        cat_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        preprocessor = ColumnTransformer(transformers=[
            ('num', num_transformer, num_cols),
            ('ord', ord_transformer, ord_cols),
            ('cat', cat_transformer, cat_cols)
        ])
        return preprocessor

    def treinar_e_comparar_modelos(self):
        """Treina e compara o modelo de Ingresso vs o modelo com 1.º Semestre usando Stratified 5-Fold."""
        X_ing = self.df[self.vars_ingresso]
        X_s1 = self.df[self.vars_semestre1]
        y = self.df['alvo_abandono']

        modelos = {
            'Regressão Logística': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=8, class_weight='balanced', random_state=42)
        }

        resultados = []
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        for nome_escopo, X in [('Ingresso (Matrícula)', X_ing), ('Com 1.º Semestre', X_s1)]:
            preprocessor = self._criar_preprocessor(X.columns.tolist())
            for nome_mod, clf in modelos.items():
                pipe = Pipeline(steps=[('prep', preprocessor), ('clf', clf)])
                scores = cross_validate(
                    pipe, X, y, cv=cv,
                    scoring=['accuracy', 'recall', 'precision', 'f1']
                )
                resultados.append({
                    'Cenário': nome_escopo,
                    'Modelo': nome_mod,
                    'Acurácia': scores['test_accuracy'].mean(),
                    'Recall (Abandono)': scores['test_recall'].mean(),
                    'Precisão (Abandono)': scores['test_precision'].mean(),
                    'F1-Score': scores['test_f1'].mean()
                })

        # Treinar o pipeline final de produção (Random Forest com 1º Semestre)
        self.pipe_final = Pipeline(steps=[
            ('prep', self._criar_preprocessor(self.vars_semestre1)),
            ('clf', RandomForestClassifier(n_estimators=150, max_depth=8, class_weight='balanced', random_state=42))
        ])
        self.pipe_final.fit(X_s1, y)
        self.df['prob_abandono'] = self.pipe_final.predict_proba(X_s1)[:, 1]
        self.df['prev_abandono'] = (self.df['prob_abandono'] >= 0.5).astype(int)

        return pd.DataFrame(resultados)

    def auditar_vieses(self):
        """Audita taxas de falsos positivos e falsos negativos por subgrupos protegidos/sensíveis."""
        subgrupos = ['genero', 'bolseiro', 'trabalhador_estudante', 'nacionalidade']
        linhas_auditoria = []

        for grupo in subgrupos:
            for val, sub_df in self.df.groupby(grupo):
                y_true = sub_df['alvo_abandono']
                y_pred = sub_df['prev_abandono']
                total = len(sub_df)
                if total < 15:
                    continue
                cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
                # tn, fp, fn, tp
                tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
                linhas_auditoria.append({
                    'Atributo': grupo,
                    'Subgrupo': str(val),
                    'N.º Alunos': total,
                    'Taxa Real Abandono': f"{y_true.mean()*100:.1f}%",
                    'Falsos Alarmes (FPR)': f"{fpr*100:.1f}%",
                    'Casos Não Detetados (FNR)': f"{fnr*100:.1f}%"
                })
        return pd.DataFrame(linhas_auditoria)

# Executar e gerar ficheiro para a app
if __name__ == '__main__':
    p = PreditorSucessoAbandono()
    df_res = p.treinar_e_comparar_modelos()
    print("=== Comparação de Modelos ===")
    print(df_res.to_string(index=False))
    print("\n=== Auditoria de Equidade (Fairness) ===")
    df_audit = p.auditar_vieses()
    print(df_audit.head(10).to_string(index=False))
