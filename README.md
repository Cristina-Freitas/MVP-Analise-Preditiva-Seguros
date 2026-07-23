# MVP de Análise Preditiva para Seguros

> **Status:** Concluído — Etapa 7 de 8 (Exportações e Documentação)

---

## ⚠️ Aviso Educacional Obrigatório

> ⚠️ **Este sistema utiliza dados sintéticos e foi desenvolvido exclusivamente para fins educacionais. Os resultados não devem ser usados para negar, aprovar, precificar ou modificar produtos de seguros reais.**

---

## Descrição do Projeto

O **MVP de Análise Preditiva para Seguros** é uma aplicação desktop Python que demonstra, de forma didática e profissional, a aplicação prática de estatística descritiva, análise exploratória, correlação de Pearson e Regressão Linear Múltipla no mercado de seguros.

A aplicação simula três alvos preditivos do setor segurador:
1. **Propensão de Contratação (%)**: Probabilidade estimada do cliente contratar uma nova apólice.
2. **Permanência Estimada (meses)**: Tempo previsto de retenção da carteira de clientes.
3. **Risco de Churn (%)**: Probabilidade de cancelamento ou não renovação do contrato.

---

## Razão da Implementação Manual (Sem Scikit-Learn / TensorFlow)

Este projeto foi construído sob uma **Regra Fundamental de Arquitetura**: é expressamente proibido utilizar bibliotecas prontas de Machine Learning (`scikit-learn`, `TensorFlow`, `Keras`, `PyTorch`, `XGBoost`, `LightGBM`, `CatBoost`) ou ferramentas de serialização opaque (`joblib`, `pickle`).

**Por que a implementação é 100% manual?**
- **Didática e Transparência**: Demonstrar o funcionamento interno da equação normal e da álgebra linear aplicada sem esconder cálculos sob caixas-pretas de bibliotecas externas.
- **Domínio Matemático**: Garantir que toda a transformação matricial, cálculo de resíduos e normalização sejam realizados por equações vetoriais explícitas utilizando exclusivamente `NumPy`.

---

## Prevenção de Data Leakage (Vazamento de Dados)

Na preparação de dados com normalização Z-score:
$$z = \frac{x - \mu_{\text{treino}}}{\sigma_{\text{treino}}}$$

Para evitar que informações do conjunto de teste influenciem o treinamento (data leakage), **as médias ($\mu$) e desvios-padrão ($\sigma$) são calculados EXCLUSIVAMENTE sobre o conjunto de treino** e reutilizados para normalizar o conjunto de teste e novos registros individuais simulados.

---

## Fórmulas Matemáticas Utilizadas

### 1. Equação Normal de Mínimos Quadrados (Pseudoinversa)
$$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_p x_p$$

$$\beta = (X^T X)^{-1} X^T y \quad \implies \quad \beta = \text{pinv}(X) \cdot y$$

Onde $\text{pinv}(X)$ é a pseudoinversa de Moore-Penrose, garantindo estabilidade numérica mesmo na presença de multicolinearidade.

### 2. Métricas de Avaliação
- **MAE (Erro Absoluto Médio)**: $\frac{1}{n} \sum |y_i - \hat{y}_i|$
- **MSE (Erro Quadrático Médio)**: $\frac{1}{n} \sum (y_i - \hat{y}_i)^2$
- **RMSE (Raiz do MSE)**: $\sqrt{\text{MSE}}$
- **$R^2$ (Coeficiente de Determinação)**: $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$

---

## Tecnologias Permitidas

- Python 3.11+
- `tkinter` / `ttk` (Interface Gráfica)
- `numpy` (Álgebra Linear e Matrizes)
- `pandas` (Manipulação de Tabelas)
- `matplotlib` (Visualização Gráfica)
- Biblioteca Padrão do Python (`json`, `csv`, `math`, `os`, `sys`, `subprocess`, `logging`, `unittest`)

---

## Estrutura do Projeto

```
MVP_Analise_Preditiva_Seguros/
│
├── main.py              — Orquestrador, verificação e auto-instalação via pip
├── config.py            — Constantes visuais, temas, parâmetros e caminhos
├── interface.py         — Interface desktop Tkinter organizada em 12 Abas
├── gerador_base.py      — Geração probabilística da base sintética de seguros
├── estatistica.py       — Estatísticas descritivas e Matriz de Pearson
├── modelo.py            — Regressão linear múltipla manual (Equação Normal)
├── predicao.py          — Preparação dos dados Z-Score e GeradorPrevisao
├── exportacoes.py       — Gerenciador de exportações (CSV, JSON, PNG, TXT)
├── visualizacoes.py     — Gráficos Matplotlib integrados ao Tkinter
├── validacoes.py        — Validação rigorosa de formulários e números
├── utils.py             — Utilitários genéricos e sistema de logging
│
├── requisitos.txt       — Dependências permitidas
├── README.md            — Esta documentação
│
├── dados/               — Armazenamento da base sintética CSV
├── exportacoes/         — Relatórios em JSON/TXT e Gráficos em PNG
├── logs/                — Log do sistema (logs/sistema.log)
└── tests/               — Suíte de 226+ testes automatizados
```

---

## Instalação e Execução

### Instalação Automática
O sistema possui autodetecção e instalação automática de dependências faltantes:

```bash
python main.py
```

Se `numpy`, `pandas` ou `matplotlib` não estiverem presentes no ambiente virtual, o `main.py` executará o `pip install` automaticamente e registrará o processo no log.

---

## Estrutura das 12 Abas da Interface

1. **Visão Geral**: Contexto do projeto e aviso legal educacional.
2. **Base Sintética**: Configuração da semente e geração da base sintética em tabela `Treeview`.
3. **Estatísticas**: Métricas descritivas completas calculadas manualmente.
4. **Análise Exploratória**: Histograma e gráficos de distribuição por variável.
5. **Correlação**: Matriz de Pearson e heatmap visual de correlação.
6. **Preparação dos Dados**: Divisão treino/teste (80/20) e normalização Z-score sem data leakage.
7. **Treinamento**: Ajuste do modelo pela Equação Normal $\beta = \text{pinv}(X)y$.
8. **Avaliação**: Comparativo de desempenho Treino vs. Teste (MAE, MSE, RMSE, R²).
9. **Coeficientes**: Exibição dos pesos $\beta_i$ e equação linear ajustada.
10. **Análise do Cliente**: Formulário com validação em tempo real para previsão individual.
11. **Console**: Acompanhamento dos registros de log em tempo real com opções de copiar/exportar.
12. **Exportações**: Painel centralizado para exportar relatórios, gráficos, CSV e salvar/carregar modelo JSON.

---

## Limitações do Modelo

- A regressão linear pressupõe relações lineares entre preditores e alvo.
- Correlação não implica causalidade direta.
- A base é sintética e gerada probabilisticamente para fins de demonstração didática.

---

## Autoria

Cristina Freitas

Projeto desenvolvido para o curso Desenvolvimento de IA para Análise Preditiva no programa SCTEC.
