# MVP de Análise Preditiva para Seguros

> **Status:** Em desenvolvimento — Etapa 2 de 8 (Estrutura do projeto)

---

## Descrição

Aplicação desktop Python com interface Tkinter que demonstra, de forma didática e profissional, conceitos de estatística, análise de dados e regressão linear múltipla aplicados ao mercado de seguros.

## Objetivo

> *Documentação completa será gerada na Etapa 7.*

## Aviso Educacional

> ⚠️ Este sistema utiliza dados **sintéticos** e foi desenvolvido exclusivamente para **fins educacionais**.  
> Os resultados **não devem ser usados** para negar, aprovar, precificar ou modificar produtos de seguros reais.

---

## Tecnologias Permitidas

- Python 3.11+
- tkinter / ttk
- numpy
- pandas
- matplotlib
- Biblioteca padrão do Python (math, statistics, random, csv, json, os, sys, subprocess, importlib, unittest, logging, threading)

## Bibliotecas Expressamente Proibidas

- scikit-learn (e todas as suas classes)
- TensorFlow / Keras
- PyTorch
- XGBoost / LightGBM / CatBoost
- Seaborn
- joblib (para serialização de modelos)
- Qualquer biblioteca que forneça modelos preditivos prontos

---

## Estrutura do Projeto

```
MVP_Analise_Preditiva_Seguros/
│
├── main.py              — Orquestrador e verificação de dependências
├── config.py            — Constantes, cores e parâmetros globais
├── interface.py         — Interface Tkinter (12 abas)
├── gerador_base.py      — Geração probabilística da base sintética
├── estatistica.py       — Estatísticas descritivas e correlação
├── modelo.py            — Regressão linear múltipla manual
├── predicao.py          — Preparação de dados e previsões
├── visualizacoes.py     — Gráficos matplotlib integrados ao Tkinter
├── validacoes.py        — Validação de dados e formulários
├── utils.py             — Funções auxiliares reutilizáveis
│
├── requisitos.txt       — Dependências permitidas
├── README.md            — Esta documentação
├── .gitignore
│
├── dados/
│   └── clientes_sinteticos.csv
├── exportacoes/
│   ├── relatorios/
│   └── graficos/
├── logs/
│   └── sistema.log
└── tests/
    ├── test_gerador_base.py
    ├── test_normalizacao.py
    ├── test_modelo.py
    ├── test_metricas.py
    ├── test_predicao.py
    └── test_validacoes.py
```

---

## Instalação e Execução

```bash
# Criar ambiente virtual
python -m venv venv

# Ativar (Windows)
venv\Scripts\activate

# Executar
python main.py
```

> A aplicação verifica e instala automaticamente as dependências permitidas na primeira execução.

---

## Fórmulas Utilizadas

> *Detalhamento completo será adicionado na Etapa 7.*

### Regressão Linear Múltipla
```
ŷ = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
```

### Equação Normal (pseudoinversa)
```
β = pinv(XᵀX) · Xᵀy
```

### Normalização Z-score
```
z = (x - média_treino) / desvio_padrão_treino
```

### Métricas
```
MAE  = média(|y - ŷ|)
MSE  = média((y - ŷ)²)
RMSE = √MSE
R²   = 1 - [Σ(y - ŷ)² / Σ(y - ȳ)²]
```

---

## Limitações

> *Seção completa será adicionada na Etapa 7.*

- Base sintética com ~100 registros (fins educacionais)
- Regressão linear múltipla não captura relações não-lineares complexas
- R² elevado não prova causalidade

---

## Autoria

Desenvolvido como MVP educacional para demonstração de conceitos de análise preditiva aplicados ao setor de seguros.
