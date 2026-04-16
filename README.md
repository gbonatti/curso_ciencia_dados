# Curso Completo de Ciência de Dados e Machine Learning

Curso teórico e prático de Ciência de Dados em Python, organizado em **8 módulos e 30 Jupyter Notebooks**. Cada notebook combina teoria em Markdown com equações LaTeX e exemplos práticos com datasets reais e sintéticos.

---

## Requisitos

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy statsmodels xgboost lightgbm mlflow
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118  # GPU (CUDA 11.8)
# ou: pip install torch torchvision  # CPU only
```

> Testado com Python 3.12 · scikit-learn 1.7 · XGBoost 3.2 · LightGBM 4.6 · PyTorch 2.x · MLflow 3.x

---

## Estrutura do Curso

```
notebooks/
├── modulo1_estatistica/
├── modulo2_preparacao_dados/
├── modulo3_fundamentos_ml/
├── modulo4_supervisionado/
├── modulo5_nao_supervisionado/
├── modulo6_redes_neurais_deep_learning/
├── modulo7_mlops/
└── modulo8_extras/
```

---

## Módulo 1 — Fundamentos de Estatística

| # | Notebook | Conteúdo | Dataset |
|---|---|---|---|
| 01 | [Variáveis e Medidas de Posição](notebooks/modulo1_estatistica/01_variaveis_medidas_posicao.ipynb) | Tipos de variáveis (nominal, ordinal, discreta, contínua), população vs amostra, média, mediana, moda — impacto de outliers, importância para ML | Tips (seaborn) |
| 02 | [Medidas de Dispersão e Outliers](notebooks/modulo1_estatistica/02_medidas_dispersao_outliers.ipynb) | Variância amostral vs populacional, desvio padrão, amplitude, quartis, IQR, boxplot, detecção e visualização de outliers | Iris, dados sintéticos |
| 03 | [Testes de Hipótese e Distribuições](notebooks/modulo1_estatistica/03_testes_hipotese_distribuicoes.ipynb) | H0/H1, erro tipo I e II, p-valor, região crítica, distribuições Normal/Bernoulli/Binomial/Uniforme/Poisson/Geométrica, Teorema do Limite Central, Lei dos Grandes Números | Dados sintéticos |
| 04 | [Correlação e Distâncias](notebooks/modulo1_estatistica/04_correlacao_distancias.ipynb) | Pearson vs Spearman (robustez a outliers), matriz de correlação, distâncias Euclidiana, Manhattan, Minkowski e Mahalanobis | California Housing |

---

## Módulo 2 — Preparação de Dados

| # | Notebook | Conteúdo | Dataset |
|---|---|---|---|
| 05 | [Ferramentas e Limpeza](notebooks/modulo2_preparacao_dados/05_ferramentas_limpeza.ipynb) | Inspeção inicial (shape, dtypes, describe), mapa de missings, remoção de duplicatas, imputação por média/mediana/moda/KNN, detecção de outliers (Z-score, IQR), winsorização | Titanic |
| 06 | [Transformações e Seleção de Features](notebooks/modulo2_preparacao_dados/06_transformacoes_features.ipynb) | Padronização vs normalização, Label Encoding vs One Hot Encoding, desbalanceamento de classes, PCA (scree plot, loadings), SelectKBest, Feature Importances, Permutation Importance | Titanic, Wine, Breast Cancer |

---

## Módulo 3 — Fundamentos de Machine Learning

| # | Notebook | Conteúdo | Dataset |
|---|---|---|---|
| 07 | [Fundamentos de ML](notebooks/modulo3_fundamentos_ml/07_fundamentos_ml.ipynb) | CRISP-DM, holdout vs K-Fold vs Stratified K-Fold vs LOOCV, data leakage (errado vs correto), Pipeline, underfitting/overfitting com polinômios, regularização L1/L2 | Iris, California Housing |
| 08 | [Métricas de Avaliação](notebooks/modulo3_fundamentos_ml/08_metricas_avaliacao.ipynb) | MAE, MSE, RMSE, R², análise de resíduos, matriz de confusão (VP/VN/FP/FN), precisão, recall, F1, análise de threshold, curva ROC-AUC, curva Precision-Recall | California Housing, Breast Cancer |

---

## Módulo 4 — Aprendizado Supervisionado

| # | Notebook | Conteúdo | Dataset |
|---|---|---|---|
| 09 | [Regressão Linear](notebooks/modulo4_supervisionado/09_regressao_linear.ipynb) | Simples vs múltipla, 5 pressupostos (VIF, homocedasticidade, Q-Q plot), MAE/MSE, gradiente descendente vs mínimos quadrados, caminho de regularização Ridge/Lasso/ElasticNet | California Housing |
| 10 | [Regressão Logística](notebooks/modulo4_supervisionado/10_regressao_logistica.ipynb) | Função sigmoid, log-loss, MLE, análise de threshold, curva ROC, efeito do parâmetro C, classificação multiclasse (Iris) | Breast Cancer, Iris |
| 11 | [Naive Bayes](notebooks/modulo4_supervisionado/11_naive_bayes.ipynb) | Teorema de Bayes (exemplo manual), GaussianNB com visualização das distribuições aprendidas, MultinomialNB para classificação de texto, Laplace Smoothing | Iris, 20 Newsgroups |
| 12 | [KNN](notebooks/modulo4_supervisionado/12_knn.ipynb) | Fronteiras de decisão para K=1/5/15/50, maldição da dimensionalidade, escolha do K via CV, impacto da escala, KNN ponderado, KNN regressão | Iris, California Housing |
| 13 | [Árvore de Decisão](notebooks/modulo4_supervisionado/13_arvore_decisao.ipynb) | Gini vs entropia (cálculo e plot), ganho de informação, visualização da árvore (plot_tree), export_text, curva overfitting × depth, GridSearchCV, poda por ccp_alpha, feature importances | Titanic, California Housing |
| 14 | [Random Forest](notebooks/modulo4_supervisionado/14_random_forest.ipynb) | Bagging vs Random Forest, OOB Error, convergência de n_estimators, feature importances com std entre árvores, efeito de max_depth no overfitting, RF para regressão | Wine, California Housing |
| 15 | [**Boosting — AdaBoost, Gradient Boosting, XGBoost, LightGBM**](notebooks/modulo4_supervisionado/15_boosting_xgboost_lightgbm.ipynb) | AdaBoost (pesos, convergência), Gradient Boosting (resíduos, gradiente), **XGBoost** (early stopping, tuning em 2 etapas, 3 tipos de feature importance), **LightGBM** (leaf-wise vs level-wise, GOSS, EFB, tuning de num_leaves), comparação final de 5 modelos (AUC + tempo), regressão com ambos | Breast Cancer, California Housing |
| 16 | [SVM](notebooks/modulo4_supervisionado/16_svm.ipynb) | Hiperplano e margem (visualização), vetores de suporte, efeito de C, Kernel Trick (linear/poly/RBF em círculos e luas), heatmap C × Gamma, GridSearchCV, SVR para regressão | Breast Cancer, make_circles, make_moons |

---

## Módulo 5 — Aprendizado Não Supervisionado

| # | Notebook | Conteúdo | Dataset |
|---|---|---|---|
| 17 | [K-Means e K-Medoids](notebooks/modulo5_nao_supervisionado/17_kmeans.ipynb) | Algoritmo passo a passo (3 iterações), K-Means++ vs random, método do cotovelo (WCSS), coeficiente de silhueta, silhouette plot detalhado, impacto da escala | make_blobs, Iris |
| 18 | [DBSCAN](notebooks/modulo5_nao_supervisionado/18_dbscan.ipynb) | K-Means vs DBSCAN em luas, classificação ponto núcleo/borda/ruído, k-distance plot para escolher ε, grid eps × MinPts | make_moons, make_blobs |
| 19 | [Agrupamento Hierárquico](notebooks/modulo5_nao_supervisionado/19_agrupamento_hierarquico.ipynb) | 4 dendrogramas (single/complete/average/ward), corte no dendrograma para escolher K, fcluster, comparação ARI/silhueta por método de ligação | Wine |
| 20 | [**Gaussian Mixture Models (GMM)**](notebooks/modulo5_nao_supervisionado/20_gmm.ipynb) | Mistura de gaussianas 1D, algoritmo EM passo a passo, soft clustering com entropia de incerteza, 4 tipos de covariância (full/tied/diag/spherical), BIC/AIC para seleção de K, GMM vs K-Means em clusters elipsoidais, comparação de métodos de clustering | make_blobs, Iris |

---

---

## Módulo 6 — Redes Neurais e Deep Learning

> **Biblioteca:** PyTorch 2.x + torchvision · Equações LaTeX com backpropagation, LSTM gates, convoluções e residual connections

| # | Notebook | Conteúdo | Dataset |
|---|---|---|---|
| 22 | [Perceptron e MLP](notebooks/modulo6_redes_neurais_deep_learning/22_perceptron_mlp.ipynb) | Neurônio artificial, funções de ativação (Sigmoid, Tanh, ReLU, Leaky ReLU, Softmax) com fórmulas e plots, problema XOR e não-linearidade, arquitetura MLP e Teorema da Aproximação Universal, implementação em PyTorch com `nn.Module` | make_moons (sintético) |
| 23 | [Backpropagation](notebooks/modulo6_redes_neurais_deep_learning/23_backpropagation.ipynb) | Otimização com gradiente descendente, regra da cadeia, derivação completa do backprop (forward + backward pass), implementação manual do algoritmo, gradiente desaparecendo (Sigmoid vs ReLU em 5/10/20 camadas), PyTorch Autograd verificado contra derivadas analíticas | XOR, regressão sintética |
| 24 | [Treinamento e Regularização](notebooks/modulo6_redes_neurais_deep_learning/24_treinamento_regularizacao_nn.ipynb) | Mini-batch GD, comparação de 5 otimizadores (SGD, Momentum, RMSprop, Adam, AdamW) com equações, learning rate schedulers (StepLR, Exponential, CosineAnnealing), Dropout e Batch Normalization com derivação, inicialização Xavier/He | make_classification (sintético) |
| 25 | [CNN — Redes Convolucionais](notebooks/modulo6_redes_neurais_deep_learning/25_cnn.ipynb) | Operação de convolução $(I*K)[i,j]$, stride e padding com fórmula de dimensão de saída, max pooling, evolução LeNet→AlexNet→VGG→ResNet (residual $H(x)=F(x)+x$), LeNet modernizado com BatchNorm, visualização de filtros aprendidos | MNIST |
| 26 | [RNN e LSTM](notebooks/modulo6_redes_neurais_deep_learning/26_rnn_lstm.ipynb) | RNN vanilla e BPTT, equações completas do LSTM (forget/input/output gates, cell state), GRU simplificado, comparação RNN vs LSTM vs GRU em série temporal, previsão multi-passo autoregressiva | Série temporal sintética |
| 27 | [Transfer Learning](notebooks/modulo6_redes_neurais_deep_learning/27_transfer_learning.ipynb) | Feature extraction vs fine-tuning, matriz de decisão por tamanho de dataset/similaridade de domínio, arquitetura ResNet18 (parâmetros por camada), comparação prática feature extraction vs fine-tuning com LR diferencial | CIFAR-10 (5 classes, subconjunto) |

---

## Módulo 7 — MLOps

> **Bibliotecas:** MLflow 3.x · scikit-learn Pipelines · joblib · scipy.stats · XGBoost

| # | Notebook | Conteúdo | Dataset |
|---|---|---|---|
| 28 | [MLOps e MLflow](notebooks/modulo7_mlops/28_mlops_mlflow.ipynb) | Ciclo de vida do modelo, componentes do MLflow (Tracking/Projects/Models/Registry), rastreamento manual de 6 experimentos com `log_param`/`log_metric`/`log_model`, autologging com `mlflow.sklearn.autolog()`, comparação programática com `search_runs()`, carregamento de modelo pelo URI | Breast Cancer, California Housing |
| 29 | [Pipelines e Deploy](notebooks/modulo7_mlops/29_pipelines_deploy.ipynb) | Data leakage demonstrado vs corrigido com Pipeline, `ColumnTransformer` para features numéricas e categóricas, `GridSearchCV` com Pipeline (notação `model__alpha`), serialização comparada (joblib vs pickle vs MLflow), simulação de serving REST (Flask/FastAPI) e batch prediction | California Housing, dataset misto sintético |
| 30 | [Monitoramento e Drift](notebooks/modulo7_mlops/30_monitoramento_drift.ipynb) | Data drift vs concept drift vs label drift, KS test com p-valor por feature, PSI (Population Stability Index) com fórmula e interpretação (0.1/0.2 thresholds), chi-quadrado para categóricas, CUSUM para detecção de mudança com latência medida, modelo estático vs retreino periódico | Sintético com drift simulado |

---

## Módulo 8 — Extras

| # | Notebook | Conteúdo |
|---|---|---|
| 21 | [Glossário e Perguntas de Entrevista](notebooks/modulo8_extras/21_glossario_entrevistas.ipynb) | Glossário com 34 termos técnicos, 24 perguntas de entrevista com respostas (estatística, fundamentos ML, algoritmos supervisionados e não supervisionados), demos visuais de Lasso vs Ridge, bias-variance e Kernel Trick |

---

## Datasets Utilizados

| Dataset | Origem | Usado em |
|---|---|---|
| California Housing | `sklearn.datasets.fetch_california_housing()` | Regressão Linear, KNN, Árvore, RF, XGBoost/LightGBM, SVM, Pipelines |
| Breast Cancer Wisconsin | `sklearn.datasets.load_breast_cancer()` | Regressão Logística, SVM, XGBoost/LightGBM, MLflow |
| Iris | `sklearn.datasets.load_iris()` | KNN, Naive Bayes, Regressão Logística, K-Means, GMM |
| Wine | `sklearn.datasets.load_wine()` | PCA, Random Forest, Agrupamento Hierárquico |
| Titanic | `seaborn.load_dataset('titanic')` | Limpeza de dados, Árvore de Decisão |
| 20 Newsgroups | `sklearn.datasets.fetch_20newsgroups()` | Naive Bayes (texto) |
| Tips | `seaborn.load_dataset('tips')` | Medidas de posição |
| MNIST | `torchvision.datasets.MNIST` | CNN (LeNet modernizado) |
| CIFAR-10 | `torchvision.datasets.CIFAR10` | Transfer Learning (ResNet18) |
| Dados sintéticos | `make_blobs`, `make_circles`, `make_moons`, `make_classification` | DBSCAN, SVM, K-Means, GMM, MLP, RNN, Monitoramento |

---

## Como Usar

```bash
# Instalar dependências (ML clássico)
pip install numpy pandas matplotlib seaborn scikit-learn scipy statsmodels xgboost lightgbm mlflow

# Instalar PyTorch (escolha uma opção)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118  # GPU CUDA 11.8
pip install torch torchvision  # CPU only

# Iniciar Jupyter
jupyter notebook notebooks/
```

Sugestão de ordem de estudo: siga a numeração dos notebooks (01 → 30). Os módulos 1–3 são pré-requisitos para os módulos 4–7.

---

## Notas Técnicas de Compatibilidade

| Biblioteca | Versão | Observações |
|---|---|---|
| scikit-learn | ≥ 1.5 | `multi_class` removido de `LogisticRegression`; usar `solver='lbfgs'` (já multinomial por padrão) |
| scikit-learn | ≥ 1.6 | `sparse_output=False` em `OneHotEncoder` (era `sparse=False`) |
| XGBoost | ≥ 3.x | `early_stopping_rounds` no construtor, não em `.fit()`; `evals_result()` via método |
| LightGBM | ≥ 4.x | `lgb.record_evaluation(dict)` na lista `callbacks`; parâmetro `evals_result` removido de `lgb.train()` |
| matplotlib | ≥ 3.6 | Estilo renomeado para `seaborn-v0_8-whitegrid` |
| PyTorch torchvision | ≥ 0.13 | `models.ResNet18_Weights.DEFAULT` em vez de `pretrained=True` (deprecated) |

