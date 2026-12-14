import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from modelos_ml import PreditorSucessoAbandono

st.set_page_config(
    page_title="Preditor de Sucesso e Abandono Académico | Tema 3",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Preditor de Sucesso e Abandono Académico")
st.subheader("UC 04914 - Introdução à Inteligência Artificial | Tema 3")

st.markdown("""
Esta plataforma permite:
1. **Simular em tempo real** o risco de abandono escolar de um estudante (momento de ingresso vs. 1.º semestre).
2. **Comparar modelos de Machine Learning** (Regressão Logística vs. Random Forest).
3. **Auditar a equidade algorítmica (Fairness)** por subgrupos sensíveis (género, bolseiro, trabalhador-estudante).
""")

@st.cache_resource
def carregar_modelo():
    p = PreditorSucessoAbandono("Tema03_Preditor_Sucesso_Abandono.xlsx")
    df_comparacao = p.treinar_e_comparar_modelos()
    df_auditoria = p.auditar_vieses()
    return p, df_comparacao, df_auditoria

try:
    preditor, df_comp, df_audit = carregar_modelo()
    dados_carregados = True
except Exception as e:
    st.error(f"Erro ao carregar o ficheiro de dados: {e}")
    dados_carregados = False

if dados_carregados:
    tab1, tab2, tab3 = st.tabs(["🚀 Simulador de Risco Individual", "📊 Comparação de Modelos", "⚖️ Auditoria Ética & Vieses"])

    with tab1:
        st.subheader("Simulação de Risco de Abandono")
        col_form1, col_form2, col_form3 = st.columns(3)

        with col_form1:
            st.markdown("**Dados Sociodemográficos**")
            genero = st.selectbox("Género", ["F", "M"])
            idade = st.number_input("Idade de Ingresso", min_value=17, max_value=65, value=19)
            nacionalidade = st.selectbox("Nacionalidade", ["Portuguesa", "Brasileira", "PALOP", "Outra UE", "Outra"])
            estado_civil = st.selectbox("Estado Civil", ["solteiro", "casado", "outro"])
            escolaridade_mae = st.selectbox("Escolaridade da Mãe", ["Básico 1.º ciclo", "Básico 2.º/3.º ciclo", "Secundário", "Licenciatura", "Mestrado/Doutoramento"])
            escolaridade_pai = st.selectbox("Escolaridade do Pai", ["Básico 1.º ciclo", "Básico 2.º/3.º ciclo", "Secundário", "Licenciatura", "Mestrado/Doutoramento"])

        with col_form2:
            st.markdown("**Condição e Acesso**")
            cursos_reais = sorted(preditor.df["curso"].dropna().unique().tolist())
            curso = st.selectbox("Curso", cursos_reais)
            regime = st.selectbox("Regime", ["Diurno", "Pós-laboral"])
            bolseiro = st.selectbox("Bolseiro de Ação Social?", ["não", "sim"])
            trabalhador = st.selectbox("Trabalhador-Estudante?", ["não", "sim"])
            deslocado = st.selectbox("Estudante Deslocado?", ["não", "sim"])
            distancia = st.number_input("Distância de Residência (km)", value=15.0)
            propinas = st.selectbox("Propinas em Dia?", ["sim", "não"])
            devedor = st.selectbox("Situação Devedora?", ["não", "sim"])

        with col_form3:
            st.markdown("**Desempenho no 1.º Semestre**")
            incluir_s1 = st.checkbox("Incluir dados do 1.º Semestre?", value=True)
            nota_acesso = st.slider("Nota de Acesso (0-200)", 95.0, 200.0, 135.0)
            horas_estudo = st.number_input("Horas de Estudo Autónomo / Semana", value=15)
            
            if incluir_s1:
                assiduidade = st.slider("Assiduidade no 1.º ano (%)", 0.0, 100.0, 85.0)
                ects_insc_s1 = st.number_input("ECTS Inscritos no S1", value=30)
                ects_aprov_s1 = st.slider("ECTS Aprovados no S1", 0, 30, 24)
                media_s1 = st.slider("Média das UCs Aprovadas no S1 (10-20)", 10.0, 20.0, 13.5)
            else:
                assiduidade = 80.0
                ects_insc_s1 = 30
                ects_aprov_s1 = 30
                media_s1 = 14.0

        if st.button("🔮 Calcular Risco de Abandono"):
            aluno_dict = {
                'genero': genero, 'idade_ingresso': idade, 'nacionalidade': nacionalidade,
                'estado_civil': estado_civil, 'curso': curso, 'regime': regime,
                'contingente_maiores23': 'não', 'escolaridade_mae': escolaridade_mae,
                'escolaridade_pai': escolaridade_pai, 'profissao_mae': 'Especialistas',
                'profissao_pai': 'Especialistas', 'trabalhador_estudante': trabalhador,
                'bolseiro': bolseiro, 'deslocado': deslocado, 'distancia_residencia_km': distancia,
                'nota_secundario': nota_acesso / 10.0, 'nota_acesso': nota_acesso,
                'propinas_em_dia': propinas, 'devedor': devedor, 'horas_estudo_semana': horas_estudo,
                'taxa_desemprego_regional': 6.5, 'crescimento_pib': 1.8,
                'assiduidade_pct': assiduidade, 'ects_inscritos_s1': ects_insc_s1,
                'ects_aprovados_s1': ects_aprov_s1, 'media_s1': media_s1
            }
            aluno_df = pd.DataFrame([aluno_dict])
            prob_abandono = preditor.pipe_final.predict_proba(aluno_df[preditor.vars_semestre1])[0, 1]

            st.write("---")
            col_res1, col_res2 = st.columns([1, 2])
            with col_res1:
                st.metric("Probabilidade de Abandono", f"{prob_abandono*100:.1f}%")
                if prob_abandono >= 0.50:
                    st.error("⚠️ **Risco Elevado de Abandono Escolar**")
                elif prob_abandono >= 0.30:
                    st.warning("⚡ **Risco Moderado (Acompanhamento Recomendado)**")
                else:
                    st.success("✅ **Risco Reduzido / Percurso Estável**")

            with col_res2:
                st.markdown("**Intervenção Recomendada (Apoio Pedagógico):**")
                if prob_abandono >= 0.50:
                    st.write("- Sinalização imediata aos Serviços de Ação Social / Tutoria Académica.")
                    st.write("- Verificação de eventuais dificuldades financeiras (propinas em atraso) ou sobrecarga laboral.")
                    st.write("- Programa de mentoria para recuperação de ECTS em atraso.")
                else:
                    st.write("- Manutenção do plano normal de estudos e acompanhamento tutorial de rotina.")

    with tab2:
        st.subheader("Resultados Empíricos: Ingresso vs. 1.º Semestre")
        st.dataframe(df_comp.style.format({
            'Acurácia': '{:.1%}', 'Recall (Abandono)': '{:.1%}',
            'Precisão (Abandono)': '{:.1%}', 'F1-Score': '{:.3f}'
        }), use_container_width=True)

        st.info("""
        💡 **Conclusão Pedagógica:**
        - **No momento da matrícula (Ingresso):** O modelo alcança ~70% de acurácia, identificando fragilidades socioeconómicas iniciais.
        - **Após o 1.º Semestre:** A inclusão de `ects_aprovados_s1` e `assiduidade_pct` eleva a acurácia para ~74% e o F1-Score sobe substancialmente.
        - **Trade-off de Intervenção:** O momento de ingresso permite prevenção primária; o 1.º semestre permite intervenção cirúrgica com maior precisão.
        """)

    with tab3:
        st.subheader("Auditoria de Equidade (Fairness) e Prevenção de Vieses")
        st.markdown("""
        Análise de **Taxas de Falsos Alarmes (FPR)** e **Casos Não Detetados (FNR)** por grupo sensível para garantir que o algoritmo não discrimina nem penaliza sistematicamente determinadas minorias.
        """)
        st.dataframe(df_audit, use_container_width=True)
