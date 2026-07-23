# -*- coding: utf-8 -*-
"""
estatistica.py — Análises Estatísticas e Correlação
====================================================
Módulo responsável por todos os cálculos estatísticos descritivos
e pela análise de correlação entre variáveis numéricas da base
sintética de clientes.

REGRA DO PROJETO: Toda a aritmética é feita manualmente via numpy.
Nenhuma função de Machine Learning ou de modelagem preditiva é usada.
Estatísticas descritivas (média, mediana, etc.) NÃO são modelagem
preditiva e, portanto, o uso de numpy é permitido e adequado.

Responsabilidade única: fornecer uma visão estatística da base de dados
para que o usuário compreenda a distribuição e as relações entre variáveis
ANTES de treinar o modelo de regressão.

Classes implementadas:
    AnalisadorEstatistico: Calcula estatísticas descritivas de cada
        coluna numérica (média, mediana, moda, variância, desvio-padrão,
        quartis, assimetria, curtose, mínimo, máximo).
    AnalisadorCorrelacao: Calcula a matriz de correlação de Pearson entre
        variáveis numéricas e interpreta o grau de correlação.

Por que calcular estatísticas antes da regressão?
    Entender a distribuição dos dados é fundamental para:
    - Detectar outliers que possam enviesar o modelo.
    - Verificar se as variáveis têm variação suficiente para contribuir.
    - Confirmar que as relações geradas pelo gerador são realistas.
    - Identificar multicolinearidade entre preditoras (via correlação).

Uso:
    from estatistica import AnalisadorEstatistico, AnalisadorCorrelacao

    analisador = AnalisadorEstatistico(df)
    resumo = analisador.calcular_todas()

    correlacao = AnalisadorCorrelacao(df)
    matriz = correlacao.calcular_matriz()
    pares = correlacao.pares_mais_correlacionados(n=5)
"""

import math
from typing import Any

import numpy as np
import pandas as pd


# ============================================================
# Constantes de interpretação estatística
# ============================================================

# Limites para interpretação da correlação de Pearson (r).
# Convenção amplamente adotada em ciências sociais e análise de dados.
# Valores absolutos: quanto mais próximo de 1.0, mais forte a correlação.
LIMITES_CORRELACAO: list[tuple[float, str]] = [
    (1.00, "Perfeita"),
    (0.90, "Muito forte"),
    (0.70, "Forte"),
    (0.50, "Moderada"),
    (0.30, "Fraca"),
    (0.10, "Muito fraca"),
    (0.00, "Nula"),
]

# Colunas que representam variáveis numéricas de entrada (preditoras)
# na análise estatística padrão da base de clientes.
COLUNAS_NUMERICAS_PADRAO: list[str] = [
    "idade",
    "renda_codigo",
    "tempo_emprego",
    "possui_imovel",
    "possui_veiculo",
    "credito_score",
    "quantidade_filhos",
    "possui_seguro",
    "quantidade_seguros_ativos",
]

# Colunas que representam as variáveis-alvo (o que o modelo prediz)
COLUNAS_ALVO: list[str] = [
    "propensao_contratacao",
    "permanencia_estimada",
    "risco_churn",
]


# ============================================================
# Classe 1 — Estatísticas Descritivas
# ============================================================

class AnalisadorEstatistico:
    """
    Calcula estatísticas descritivas completas para cada coluna numérica
    de um DataFrame de clientes de seguros.

    Todas as métricas são calculadas manualmente usando numpy, sem
    nenhuma função de modelagem ou de Machine Learning.

    Métricas calculadas por coluna:
        - Contagem de valores não-nulos
        - Média aritmética
        - Mediana (percentil 50)
        - Moda (valor mais frequente)
        - Variância amostral (divisor n-1, correção de Bessel)
        - Desvio-padrão amostral
        - Mínimo e Máximo
        - Amplitude (máximo - mínimo)
        - Quartis Q1 (25%) e Q3 (75%)
        - Intervalo interquartil — IQR (Q3 - Q1)
        - Coeficiente de variação (desvio/média × 100)
        - Assimetria (skewness): positiva = cauda à direita
        - Curtose (kurtosis): >0 = mais pontiaguda que normal

    Atributos:
        df (pd.DataFrame): DataFrame de entrada.
        colunas (list[str]): Colunas numéricas a analisar.
        _cache (dict): Resultados calculados por calcular_todas(),
            armazenados para evitar recálculo.

    Exemplo:
        analisador = AnalisadorEstatistico(df)
        stats = analisador.calcular_todas()
        print(stats["idade"]["media"])
    """

    def __init__(
        self,
        df: pd.DataFrame,
        colunas: list[str] | None = None,
    ) -> None:
        """
        Inicializa o analisador com o DataFrame e as colunas de interesse.

        Parâmetros:
            df (pd.DataFrame): DataFrame contendo os dados dos clientes.
            colunas (list[str] | None): Lista de colunas numéricas a analisar.
                Se None, usa COLUNAS_NUMERICAS_PADRAO + COLUNAS_ALVO.

        Exceções:
            ValueError: Se o DataFrame estiver vazio.
            ValueError: Se nenhuma das colunas informadas existir no DataFrame.
        """
        if df.empty:
            raise ValueError(
                "O DataFrame está vazio. Execute o gerador antes de analisar."
            )

        if colunas is None:
            colunas = COLUNAS_NUMERICAS_PADRAO + COLUNAS_ALVO

        # Filtra apenas as colunas que existem no DataFrame
        colunas_validas = [c for c in colunas if c in df.columns]
        if not colunas_validas:
            raise ValueError(
                f"Nenhuma das colunas informadas existe no DataFrame. "
                f"Colunas solicitadas: {colunas}. "
                f"Colunas disponíveis: {list(df.columns)}"
            )

        self.df: pd.DataFrame = df.copy()
        self.colunas: list[str] = colunas_validas
        self._cache: dict[str, dict[str, Any]] = {}

    # ----------------------------------------------------------
    # Métodos públicos
    # ----------------------------------------------------------

    def calcular_todas(self) -> dict[str, dict[str, Any]]:
        """
        Calcula todas as estatísticas descritivas para cada coluna numérica.

        Os resultados são armazenados em cache: chamadas subsequentes
        retornam imediatamente sem recalcular.

        Retorno:
            dict[str, dict[str, Any]]: Dicionário onde cada chave é o
                nome de uma coluna e o valor é outro dicionário com
                as métricas calculadas (veja _calcular_coluna()).

        Exemplo:
            stats = analisador.calcular_todas()
            print(f"Média de idade: {stats['idade']['media']:.1f} anos")
        """
        if self._cache:
            return self._cache

        for coluna in self.colunas:
            valores = self.df[coluna].dropna().to_numpy(dtype=float)
            self._cache[coluna] = self._calcular_coluna(coluna, valores)

        return self._cache

    def calcular_coluna(self, coluna: str) -> dict[str, Any]:
        """
        Calcula as estatísticas de uma única coluna pelo nome.

        Parâmetros:
            coluna (str): Nome da coluna a analisar.

        Retorno:
            dict[str, Any]: Dicionário com as métricas da coluna.

        Exceções:
            ValueError: Se a coluna não existir no DataFrame.
        """
        if coluna not in self.df.columns:
            raise ValueError(
                f"Coluna '{coluna}' não encontrada no DataFrame."
            )

        # Usa o cache se já calculado
        if coluna in self._cache:
            return self._cache[coluna]

        valores = self.df[coluna].dropna().to_numpy(dtype=float)
        resultado = self._calcular_coluna(coluna, valores)
        self._cache[coluna] = resultado
        return resultado

    def obter_resumo_tabular(self) -> pd.DataFrame:
        """
        Retorna as estatísticas de todas as colunas como um DataFrame.

        Útil para exibição na interface ou exportação para CSV.

        Retorno:
            pd.DataFrame: Tabela com métricas nas linhas e colunas nos índices.
        """
        todas = self.calcular_todas()
        return pd.DataFrame(todas).T

    # ----------------------------------------------------------
    # Métodos privados — cálculo efetivo
    # ----------------------------------------------------------

    def _calcular_coluna(self, nome: str, valores: np.ndarray) -> dict[str, Any]:
        """
        Calcula todas as métricas descritivas de um array numpy.

        Parâmetros:
            nome (str): Nome da coluna (para inclusão no resultado).
            valores (np.ndarray): Array de valores numéricos (sem NaN).

        Retorno:
            dict[str, Any]: Dicionário com todas as métricas calculadas.
        """
        n = len(valores)

        if n == 0:
            return self._resultado_vazio(nome)

        media = float(np.mean(valores))
        mediana = float(np.median(valores))
        moda = self._calcular_moda(valores)
        variancia = float(np.var(valores, ddof=1)) if n > 1 else 0.0
        desvio_padrao = math.sqrt(variancia)
        minimo = float(np.min(valores))
        maximo = float(np.max(valores))
        amplitude = maximo - minimo
        q1 = float(np.percentile(valores, 25))
        q3 = float(np.percentile(valores, 75))
        iqr = q3 - q1

        # Coeficiente de Variação (CV): desvio-padrão relativo à média.
        # Indica o quanto o conjunto de dados é heterogêneo.
        # CV > 30% sugere alta dispersão; indefinido se média ≈ 0.
        cv = (desvio_padrao / abs(media) * 100) if abs(media) > 1e-10 else float("nan")

        # Assimetria de Pearson (skewness): mede o desvio da simetria.
        # Positivo → cauda à direita (outliers altos); Negativo → à esquerda.
        assimetria = self._calcular_assimetria(valores, media, desvio_padrao, n)

        # Curtose (excess kurtosis): compara com a distribuição normal (=0).
        # Positivo (leptocúrtica) → picos mais altos, caudas mais pesadas.
        # Negativo (platicúrtica) → distribuição mais achatada.
        curtose = self._calcular_curtose(valores, media, desvio_padrao, n)

        return {
            "coluna": nome,
            "contagem": n,
            "media": round(media, 4),
            "mediana": round(mediana, 4),
            "moda": round(moda, 4),
            "variancia": round(variancia, 4),
            "desvio_padrao": round(desvio_padrao, 4),
            "minimo": round(minimo, 4),
            "maximo": round(maximo, 4),
            "amplitude": round(amplitude, 4),
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "coef_variacao_pct": round(cv, 2) if not math.isnan(cv) else None,
            "assimetria": round(assimetria, 4),
            "curtose": round(curtose, 4),
        }

    def _calcular_moda(self, valores: np.ndarray) -> float:
        """
        Calcula a moda de um array (valor com maior frequência absoluta).

        Em caso de empate, retorna o menor valor entre os mais frequentes,
        seguindo a convenção do numpy/scipy.

        Parâmetros:
            valores (np.ndarray): Array numérico sem NaN.

        Retorno:
            float: Valor da moda.
        """
        # np.unique com return_counts=True retorna valores únicos e suas contagens
        valores_unicos, contagens = np.unique(valores, return_counts=True)
        idx_moda = int(np.argmax(contagens))
        return float(valores_unicos[idx_moda])

    def _calcular_assimetria(
        self, valores: np.ndarray, media: float, desvio: float, n: int
    ) -> float:
        """
        Calcula a assimetria amostral (skewness) pelo método de momentos.

        Fórmula (momento central padronizado de ordem 3):
            skewness = [n / ((n-1)(n-2))] × Σ[(xi - x̄)³ / s³]

        O fator de correção n/((n-1)(n-2)) é a correção de Fisher para
        amostras (análogo à correção de Bessel na variância amostral).

        Parâmetros:
            valores (np.ndarray): Array de valores.
            media (float): Média dos valores.
            desvio (float): Desvio-padrão amostral.
            n (int): Quantidade de valores.

        Retorno:
            float: Coeficiente de assimetria. 0.0 se n < 3 ou desvio ≈ 0.
        """
        if n < 3 or desvio < 1e-10:
            return 0.0

        # Soma dos cubos das diferenças padronizadas
        soma_cubos = float(np.sum(((valores - media) / desvio) ** 3))
        fator_correcao = n / ((n - 1) * (n - 2))
        return fator_correcao * soma_cubos

    def _calcular_curtose(
        self, valores: np.ndarray, media: float, desvio: float, n: int
    ) -> float:
        """
        Calcula a curtose amostral em excesso (excess kurtosis) pelo método de momentos.

        Curtose em excesso = curtose bruta − 3 (subtrai o valor da distribuição normal).
        Resultado = 0 para uma distribuição normal perfeita.

        Fórmula:
            kurtosis = [n(n+1) / ((n-1)(n-2)(n-3))] × Σ[(xi-x̄)⁴/s⁴]
                       − 3(n-1)² / ((n-2)(n-3))

        Parâmetros:
            valores (np.ndarray): Array de valores.
            media (float): Média dos valores.
            desvio (float): Desvio-padrão amostral.
            n (int): Quantidade de valores.

        Retorno:
            float: Curtose em excesso. 0.0 se n < 4 ou desvio ≈ 0.
        """
        if n < 4 or desvio < 1e-10:
            return 0.0

        soma_quartas = float(np.sum(((valores - media) / desvio) ** 4))
        termo1 = (n * (n + 1)) / ((n - 1) * (n - 2) * (n - 3)) * soma_quartas
        termo2 = (3 * (n - 1) ** 2) / ((n - 2) * (n - 3))
        return termo1 - termo2

    def _resultado_vazio(self, nome: str) -> dict[str, Any]:
        """
        Retorna um dicionário de métricas com None para colunas sem dados.

        Parâmetros:
            nome (str): Nome da coluna vazia.

        Retorno:
            dict[str, Any]: Dicionário com todas as chaves e valores None.
        """
        chaves = [
            "coluna", "contagem", "media", "mediana", "moda",
            "variancia", "desvio_padrao", "minimo", "maximo",
            "amplitude", "q1", "q3", "iqr",
            "coef_variacao_pct", "assimetria", "curtose",
        ]
        resultado = {k: None for k in chaves}
        resultado["coluna"] = nome
        resultado["contagem"] = 0
        return resultado


# ============================================================
# Classe 2 — Correlação de Pearson
# ============================================================

class AnalisadorCorrelacao:
    """
    Calcula e interpreta a matriz de correlação de Pearson entre
    pares de variáveis numéricas da base de clientes.

    A correlação de Pearson (r) mede a força e a direção da relação
    LINEAR entre duas variáveis. Varia de -1.0 a +1.0:
        r = +1.0: correlação linear positiva perfeita
        r =  0.0: sem correlação linear
        r = -1.0: correlação linear negativa perfeita

    IMPORTANTE: Correlação ≠ Causalidade. A existência de correlação
    entre duas variáveis não implica que uma causa a outra.

    Implementação manual: a fórmula usada é a covariância de Pearson:
        r(X, Y) = Σ[(xi - x̄)(yi - ȳ)] / sqrt[Σ(xi-x̄)² × Σ(yi-ȳ)²]

    Na prática, usamos np.corrcoef que implementa essa fórmula de forma
    vetorizada e numericamente estável.

    Atributos:
        df (pd.DataFrame): DataFrame de entrada.
        colunas (list[str]): Colunas numéricas incluídas na análise.
        _matriz (pd.DataFrame | None): Matriz de correlação calculada
            (armazenada em cache após o primeiro cálculo).

    Exemplo:
        corr = AnalisadorCorrelacao(df)
        matriz = corr.calcular_matriz()
        print(matriz)

        pares = corr.pares_mais_correlacionados(n=5)
        for p in pares:
            print(f"{p['var1']} × {p['var2']}: r = {p['r']:.3f} ({p['interpretacao']})")
    """

    def __init__(
        self,
        df: pd.DataFrame,
        colunas: list[str] | None = None,
    ) -> None:
        """
        Inicializa o analisador de correlação.

        Parâmetros:
            df (pd.DataFrame): DataFrame com os dados dos clientes.
            colunas (list[str] | None): Colunas a incluir na matriz.
                Se None, usa COLUNAS_NUMERICAS_PADRAO + COLUNAS_ALVO.

        Exceções:
            ValueError: Se o DataFrame estiver vazio.
            ValueError: Se houver menos de 2 colunas numéricas válidas.
        """
        if df.empty:
            raise ValueError("O DataFrame está vazio.")

        if colunas is None:
            colunas = COLUNAS_NUMERICAS_PADRAO + COLUNAS_ALVO

        colunas_validas = [c for c in colunas if c in df.columns]
        if len(colunas_validas) < 2:
            raise ValueError(
                f"São necessárias pelo menos 2 colunas numéricas para calcular "
                f"a correlação. Encontradas: {colunas_validas}"
            )

        self.df: pd.DataFrame = df[colunas_validas].copy()
        self.colunas: list[str] = colunas_validas
        self._matriz: pd.DataFrame | None = None

    # ----------------------------------------------------------
    # Métodos públicos
    # ----------------------------------------------------------

    def calcular_matriz(self) -> pd.DataFrame:
        """
        Calcula a matriz de correlação de Pearson entre todas as colunas.

        O resultado é armazenado em cache para evitar recálculo.

        Retorno:
            pd.DataFrame: Matriz simétrica n×n com os coeficientes de
                correlação de Pearson. Diagonal principal = 1.0.
        """
        if self._matriz is not None:
            return self._matriz

        # np.corrcoef calcula a matriz de correlação usando a fórmula de Pearson.
        # Transpomos (.T) porque corrcoef espera variáveis nas linhas.
        dados = self.df.to_numpy(dtype=float)
        matriz_np = np.corrcoef(dados.T)

        # Converte para DataFrame com rótulos legíveis
        self._matriz = pd.DataFrame(
            matriz_np,
            index=self.colunas,
            columns=self.colunas,
        )
        return self._matriz

    def obter_correlacao_par(self, var1: str, var2: str) -> float:
        """
        Retorna o coeficiente de correlação de Pearson entre dois pares específicos.

        Parâmetros:
            var1 (str): Nome da primeira variável.
            var2 (str): Nome da segunda variável.

        Retorno:
            float: Coeficiente r ∈ [-1, 1].

        Exceções:
            ValueError: Se alguma das variáveis não estiver na matriz.
        """
        for var in (var1, var2):
            if var not in self.colunas:
                raise ValueError(
                    f"Variável '{var}' não encontrada. "
                    f"Disponíveis: {self.colunas}"
                )

        matriz = self.calcular_matriz()
        return round(float(matriz.loc[var1, var2]), 6)

    def pares_mais_correlacionados(
        self,
        n: int = 10,
        excluir_diagonal: bool = True,
        valor_absoluto: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Retorna os N pares de variáveis com maior correlação (absoluta).

        Parâmetros:
            n (int): Quantidade de pares a retornar (padrão: 10).
            excluir_diagonal (bool): Exclui a diagonal (r = 1.0 com si mesmo).
            valor_absoluto (bool): Ordena por |r| se True (captura correlações
                negativas fortes também). Padrão: True.

        Retorno:
            list[dict]: Lista de dicionários, cada um com:
                - var1, var2 (str): Nomes das variáveis
                - r (float): Coeficiente de correlação
                - r_abs (float): |r|
                - interpretacao (str): Categoria textual da correlação
        """
        matriz = self.calcular_matriz()
        pares: list[dict[str, Any]] = []

        # Percorre apenas o triângulo superior para evitar duplicatas
        for i in range(len(self.colunas)):
            for j in range(i + 1, len(self.colunas)):
                r = float(matriz.iloc[i, j])
                if excluir_diagonal and abs(r) >= 1.0 - 1e-10:
                    continue

                pares.append({
                    "var1": self.colunas[i],
                    "var2": self.colunas[j],
                    "r": round(r, 6),
                    "r_abs": round(abs(r), 6),
                    "interpretacao": self._interpretar_correlacao(r),
                })

        # Ordena por |r| decrescente
        chave_ordenacao = "r_abs" if valor_absoluto else "r"
        pares.sort(key=lambda p: p[chave_ordenacao], reverse=True)
        return pares[:n]

    def correlacoes_com_alvo(self, alvo: str) -> list[dict[str, Any]]:
        """
        Retorna a correlação de todas as colunas preditoras com uma variável-alvo.

        Útil para identificar quais variáveis têm maior poder preditivo
        sobre o alvo de interesse.

        Parâmetros:
            alvo (str): Nome da variável-alvo (deve estar nas colunas).

        Retorno:
            list[dict]: Lista de pares ordenados por |r| decrescente,
                excluindo o alvo consigo mesmo.

        Exceções:
            ValueError: Se o alvo não estiver nas colunas.
        """
        if alvo not in self.colunas:
            raise ValueError(
                f"Alvo '{alvo}' não encontrado nas colunas analisadas: {self.colunas}"
            )

        matriz = self.calcular_matriz()
        resultado: list[dict[str, Any]] = []

        for coluna in self.colunas:
            if coluna == alvo:
                continue
            r = float(matriz.loc[coluna, alvo])
            resultado.append({
                "variavel": coluna,
                "alvo": alvo,
                "r": round(r, 6),
                "r_abs": round(abs(r), 6),
                "interpretacao": self._interpretar_correlacao(r),
            })

        resultado.sort(key=lambda p: p["r_abs"], reverse=True)
        return resultado

    # ----------------------------------------------------------
    # Métodos privados
    # ----------------------------------------------------------

    def _interpretar_correlacao(self, r: float) -> str:
        """
        Classifica o coeficiente de correlação em uma categoria textual.

        Usa a convenção de Cohen (1988) adaptada, que é amplamente adotada
        nas ciências sociais e em análise de dados aplicada.

        Parâmetros:
            r (float): Coeficiente de Pearson em [-1, 1].

        Retorno:
            str: Categoria textual da correlação.
        """
        r_abs = abs(r)
        for limite, categoria in LIMITES_CORRELACAO:
            if r_abs >= limite:
                # Adiciona "Negativa" ou "Positiva" para valores não nulos
                if limite > 0.00:
                    direcao = "Positiva" if r >= 0 else "Negativa"
                    return f"{categoria} {direcao}"
                return categoria
        return "Nula"
