# Sistema Híbrido de Busca e Classificação de Textos Jornalísticos

## 📌 Resumo do Projeto
Este projeto foi desenvolvido como parte do programa **CTE-IA Fase 2 - Processamento de Linguagem Natural (NLP)**. O objetivo principal é construir, avaliar e interpretar sistemas modernos de Recuperação de Informação (IR) e Classificação de Textos utilizando notícias da Folha de S.Paulo. 

Através da combinação de métodos tradicionais (Busca Lexical) e modelos baseados em Transformers (Busca Semântica), propõe-se um **Sistema de Busca Híbrida**. Além disso, aplicam-se algoritmos supervisionados para a categorização automática dos textos jornalísticos.

## 🎯 Objetivos Específicos
1. **Auditoria e Análise Exploratória**: Compreender as limitações e a distribuição do dataset (viés de veículo, truncamento de texto).
2. **Busca Lexical (TF-IDF)**: Implementar uma busca baseada em frequência estatística de N-gramas.
3. **Busca Semântica (Sentence Transformers)**: Utilizar embeddings densos (`paraphrase-multilingual-MiniLM-L12-v2`) para capturar o contexto das queries.
4. **Classificação Multiclasse**: Treinar e avaliar um modelo de Regressão Logística com *Hyperparameter Tuning* (GridSearchCV) para prever as categorias das notícias (e.g., Mercado, Poder, Esporte).
5. **Busca Híbrida (Hybrid Search)**: Desenvolver um motor customizado combinando *scores* normalizados de ambas as buscas (TF-IDF + Semântica) por meio de um peso adaptativo ponderado ($\alpha$).
6. **Interpretabilidade Visual**: Aplicar PCA (Análise de Componentes Principais) aos vetores de alta dimensionalidade para observar os agrupamentos e a sobreposição das classes semânticas.

## 📂 Estrutura do Repositório

- `projeto_final.ipynb`: Notebook Jupyter contendo todo o código-fonte, desenvolvimento analítico, execuções e resultados e análises (gráficos de PCA e Matrizes de Confusão).
- `folha_noticias_amostra.csv`: Base de dados utilizada no projeto (Amostra de textos jornalísticos).
- `README.md`: Documentação acadêmica atual.

> **Nota:** Todos os demais arquivos temporários, bases completas e scripts auxiliares não estão versionados para manter o repositório focado nos artefatos entregáveis principais.

## 🛠️ Tecnologias e Bibliotecas
- **Linguagem**: Python 3.12+
- **Manipulação de Dados**: `pandas`, `numpy`
- **Machine Learning & NLP**: `scikit-learn` (TF-IDF, LogisticRegression, PCA)
- **Deep Learning / Transformers**: `sentence-transformers` (Hugging Face)
- **Visualização**: `matplotlib`, `seaborn`

## 📊 Principais Descobertas
* **Busca Lexical vs Semântica**: Enquanto o TF-IDF demonstrou eficácia cirúrgica para termos exatos, o modelo semântico permitiu retornar documentos com o mesmo sentido sem sobreposição exata de palavras.
* **Classificação**: O classificador atingiu uma boa F1-Score média, embora a análise de erros tenha revelado ambiguidades linguísticas típicas entre temas correlatos (como *Poder* e *Mundo* ou *Mercado*).
* **Busca Híbrida**: O ajuste flexível do parâmetro alpha provou que a combinação lexical-semântica diminui o viés individual e maximiza a precisão top-K das recuperações.

## 🚀 Como Executar
1. Instale as dependências essenciais:
   ```bash
   pip install pandas numpy scikit-learn sentence-transformers matplotlib seaborn jupyter
   ```
2. Abra o Jupyter Notebook:
   ```bash
   jupyter notebook projeto_final.ipynb
   ```
3. Execute as células em ordem.
