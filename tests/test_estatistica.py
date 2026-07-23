# -*- coding: utf-8 -*-
"""
test_estatistica.py — Testes dos Módulos Estatísticos
======================================================
Valida as classes AnalisadorEstatistico e AnalisadorCorrelacao
do módulo estatistica.py com foco em:
    - Correção matemática das métricas calculadas
    - Tratamento de entradas inválidas
    - Interpretação de correlações
    - Consistência dos resultados

Execução:
    python tests/test_estatistica.py
"""

import os
import sys
import math
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gerador_base import GeradorBaseSintetica
from estatistica import (
    AnalisadorEstatistico,
    AnalisadorCorrelacao,
    COLUNAS_NUMERICAS_PADRAO,
    COLUNAS_ALVO,
)


def _gerar_df(quantidade: int = 100, semente: int = 42) -> pd.DataFrame:
    return GeradorBaseSintetica(semente=semente).gerar(quantidade)


# ============================================================
# Classe 1 — AnalisadorEstatistico: valores matemáticos
# ============================================================

class TestAnalisadorEstatisticoMatematica(unittest.TestCase):
    """
    Verifica a correção matemática das métricas calculadas manualmente.
    Usa arrays com valores conhecidos para comparação exata.
    """

    def _analisador_de_array(self, valores: list[float]) -> dict:
        """Cria um AnalisadorEstatistico a partir de um array simples."""
        df = pd.DataFrame({"x": valores})
        an = AnalisadorEstatistico(df, colunas=["x"])
        return an.calcular_todas()["x"]

    def test_media_correta(self):
        """Média de [1, 2, 3, 4, 5] deve ser 3.0."""
        stats = self._analisador_de_array([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(stats["media"], 3.0, places=10)

    def test_mediana_impar(self):
        """Mediana de [1, 3, 5, 7, 9] deve ser 5.0 (elemento do meio)."""
        stats = self._analisador_de_array([1.0, 3.0, 5.0, 7.0, 9.0])
        self.assertAlmostEqual(stats["mediana"], 5.0, places=10)

    def test_mediana_par(self):
        """Mediana de [1, 2, 3, 4] deve ser 2.5 (média dos dois centrais)."""
        stats = self._analisador_de_array([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(stats["mediana"], 2.5, places=10)

    def test_moda_simples(self):
        """Moda de [1, 2, 2, 3] deve ser 2 (elemento mais frequente)."""
        stats = self._analisador_de_array([1.0, 2.0, 2.0, 3.0])
        self.assertAlmostEqual(stats["moda"], 2.0, places=10)

    def test_variancia_amostral(self):
        """
        Variância amostral de [2, 4, 4, 4, 5, 5, 7, 9] = 4.571...
        (divisor n-1, correção de Bessel — importante para amostras).
        """
        valores = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
        stats = self._analisador_de_array(valores)
        variancia_esperada = float(np.var(valores, ddof=1))
        self.assertAlmostEqual(stats["variancia"], variancia_esperada, places=4)

    def test_desvio_padrao_amostral(self):
        """Desvio-padrão deve ser a raiz quadrada da variância amostral."""
        valores = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
        stats = self._analisador_de_array(valores)
        desvio_esperado = float(np.std(valores, ddof=1))
        self.assertAlmostEqual(stats["desvio_padrao"], desvio_esperado, places=4)

    def test_minimo_e_maximo(self):
        """Mínimo e máximo devem ser os valores extremos do array."""
        stats = self._analisador_de_array([3.0, 1.0, 5.0, 2.0, 4.0])
        self.assertAlmostEqual(stats["minimo"], 1.0, places=10)
        self.assertAlmostEqual(stats["maximo"], 5.0, places=10)

    def test_amplitude(self):
        """Amplitude = máximo - mínimo."""
        stats = self._analisador_de_array([3.0, 1.0, 5.0, 2.0, 4.0])
        self.assertAlmostEqual(stats["amplitude"], 4.0, places=10)

    def test_quartis_q1_q3(self):
        """Q1 e Q3 devem ser os percentis 25 e 75."""
        valores = list(range(1, 11))  # [1, 2, ..., 10]
        stats = self._analisador_de_array(valores)
        q1_esperado = float(np.percentile(valores, 25))
        q3_esperado = float(np.percentile(valores, 75))
        self.assertAlmostEqual(stats["q1"], q1_esperado, places=4)
        self.assertAlmostEqual(stats["q3"], q3_esperado, places=4)

    def test_iqr(self):
        """IQR = Q3 - Q1."""
        valores = list(range(1, 11))
        stats = self._analisador_de_array(valores)
        self.assertAlmostEqual(stats["iqr"], stats["q3"] - stats["q1"], places=10)

    def test_distribuicao_simetrica_tem_assimetria_zero(self):
        """
        Distribuição perfeitamente simétrica deve ter assimetria ≈ 0.
        Usamos valores simétricos: [-3, -2, -1, 0, 1, 2, 3].
        """
        stats = self._analisador_de_array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
        self.assertAlmostEqual(stats["assimetria"], 0.0, places=8)

    def test_contagem_correta(self):
        """Contagem deve igualar o número de valores fornecidos."""
        stats = self._analisador_de_array([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(stats["contagem"], 5)


# ============================================================
# Classe 2 — AnalisadorEstatistico: comportamento com DataFrame real
# ============================================================

class TestAnalisadorEstatisticoDataFrame(unittest.TestCase):
    """
    Valida o AnalisadorEstatistico com o DataFrame gerado pelo gerador.
    """

    @classmethod
    def setUpClass(cls):
        cls.df = _gerar_df(100)
        cls.an = AnalisadorEstatistico(cls.df)

    def test_calcular_todas_retorna_dicionario(self):
        """calcular_todas() deve retornar um dicionário."""
        resultado = self.an.calcular_todas()
        self.assertIsInstance(resultado, dict)

    def test_todas_as_colunas_padrao_estao_presentes(self):
        """Todas as colunas padrão devem ter estatísticas calculadas."""
        resultado = self.an.calcular_todas()
        for coluna in COLUNAS_NUMERICAS_PADRAO:
            self.assertIn(coluna, resultado, f"Coluna '{coluna}' ausente.")

    def test_todas_as_colunas_alvo_estao_presentes(self):
        """As variáveis-alvo também devem ter estatísticas calculadas."""
        resultado = self.an.calcular_todas()
        for coluna in COLUNAS_ALVO:
            self.assertIn(coluna, resultado, f"Coluna '{coluna}' ausente.")

    def test_contagem_e_100_para_base_de_100(self):
        """Com 100 registros, a contagem de cada coluna deve ser 100."""
        resultado = self.an.calcular_todas()
        for coluna in COLUNAS_NUMERICAS_PADRAO[:3]:
            self.assertEqual(resultado[coluna]["contagem"], 100)

    def test_media_idade_dentro_do_intervalo_esperado(self):
        """Média de idade deve estar entre 18 e 75 (limites do gerador)."""
        resultado = self.an.calcular_todas()
        media_idade = resultado["idade"]["media"]
        self.assertGreater(media_idade, 18)
        self.assertLess(media_idade, 75)

    def test_desvio_padrao_sempre_nao_negativo(self):
        """Desvio-padrão jamais pode ser negativo."""
        resultado = self.an.calcular_todas()
        for coluna, stats in resultado.items():
            if stats["desvio_padrao"] is not None:
                self.assertGreaterEqual(
                    stats["desvio_padrao"], 0.0,
                    f"Desvio-padrão de '{coluna}' é negativo.",
                )

    def test_minimo_menor_ou_igual_a_maximo(self):
        """Mínimo deve sempre ser ≤ Máximo."""
        resultado = self.an.calcular_todas()
        for coluna, stats in resultado.items():
            if stats["minimo"] is not None and stats["maximo"] is not None:
                self.assertLessEqual(
                    stats["minimo"], stats["maximo"],
                    f"Mínimo > Máximo para '{coluna}'.",
                )

    def test_cache_retorna_mesmo_resultado(self):
        """
        Segunda chamada a calcular_todas() deve retornar o mesmo resultado
        (dados em cache, sem recálculo).
        """
        res1 = self.an.calcular_todas()
        res2 = self.an.calcular_todas()
        self.assertIs(res1, res2, "Resultado deve ser o mesmo objeto em cache.")

    def test_calcular_coluna_individual(self):
        """calcular_coluna() deve retornar as mesmas métricas de calcular_todas()."""
        todas = self.an.calcular_todas()
        individual = self.an.calcular_coluna("idade")
        self.assertEqual(todas["idade"]["media"], individual["media"])
        self.assertEqual(todas["idade"]["desvio_padrao"], individual["desvio_padrao"])

    def test_calcular_coluna_invalida_levanta_excecao(self):
        """Coluna inexistente deve lançar ValueError."""
        with self.assertRaises(ValueError):
            self.an.calcular_coluna("coluna_que_nao_existe")

    def test_obter_resumo_tabular_retorna_dataframe(self):
        """obter_resumo_tabular() deve retornar um pd.DataFrame."""
        resumo = self.an.obter_resumo_tabular()
        self.assertIsInstance(resumo, pd.DataFrame)

    def test_dataframe_vazio_levanta_excecao(self):
        """DataFrame vazio deve lançar ValueError."""
        with self.assertRaises(ValueError):
            AnalisadorEstatistico(pd.DataFrame())


# ============================================================
# Classe 3 — AnalisadorCorrelacao
# ============================================================

class TestAnalisadorCorrelacao(unittest.TestCase):
    """
    Valida a matriz de correlação de Pearson e os métodos auxiliares.
    """

    @classmethod
    def setUpClass(cls):
        cls.df = _gerar_df(100)
        cls.corr = AnalisadorCorrelacao(cls.df)

    def test_calcular_matriz_retorna_dataframe(self):
        """calcular_matriz() deve retornar um pd.DataFrame."""
        matriz = self.corr.calcular_matriz()
        self.assertIsInstance(matriz, pd.DataFrame)

    def test_matriz_e_quadrada(self):
        """A matriz deve ser quadrada (n×n)."""
        matriz = self.corr.calcular_matriz()
        self.assertEqual(matriz.shape[0], matriz.shape[1])

    def test_diagonal_e_um(self):
        """A diagonal da matriz de correlação deve ser 1.0 (correlação perfeita consigo mesmo)."""
        matriz = self.corr.calcular_matriz()
        diagonal = np.diag(matriz.to_numpy())
        np.testing.assert_array_almost_equal(
            diagonal,
            np.ones(len(diagonal)),
            decimal=10,
            err_msg="Diagonal da matriz de correlação deve ser 1.0.",
        )

    def test_matriz_e_simetrica(self):
        """A matriz deve ser simétrica: corr(X,Y) = corr(Y,X)."""
        matriz = self.corr.calcular_matriz()
        np.testing.assert_array_almost_equal(
            matriz.to_numpy(),
            matriz.to_numpy().T,
            decimal=10,
            err_msg="Matriz de correlação deve ser simétrica.",
        )

    def test_valores_entre_menos_um_e_um(self):
        """Todos os valores de correlação devem estar em [-1, 1]."""
        matriz = self.corr.calcular_matriz()
        valores = matriz.to_numpy()
        self.assertTrue(
            np.all(valores >= -1.0 - 1e-10) and np.all(valores <= 1.0 + 1e-10),
            "Todos os valores de correlação devem estar em [-1, 1].",
        )

    def test_correlacao_perfeita_positiva(self):
        """
        Duas colunas idênticas devem ter correlação exatamente 1.0.
        Testa com uma coluna duplicada artificialmente.
        """
        df_teste = pd.DataFrame({
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "b": [1.0, 2.0, 3.0, 4.0, 5.0],  # idêntica a 'a'
        })
        corr = AnalisadorCorrelacao(df_teste, colunas=["a", "b"])
        r = corr.obter_correlacao_par("a", "b")
        self.assertAlmostEqual(r, 1.0, places=10)

    def test_correlacao_perfeita_negativa(self):
        """
        Uma coluna e seu negativo devem ter correlação exatamente -1.0.
        """
        df_teste = pd.DataFrame({
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "b": [-1.0, -2.0, -3.0, -4.0, -5.0],  # negativo de 'a'
        })
        corr = AnalisadorCorrelacao(df_teste, colunas=["a", "b"])
        r = corr.obter_correlacao_par("a", "b")
        self.assertAlmostEqual(r, -1.0, places=10)

    def test_pares_mais_correlacionados_retorna_lista(self):
        """pares_mais_correlacionados() deve retornar uma lista de dicionários."""
        pares = self.corr.pares_mais_correlacionados(n=5)
        self.assertIsInstance(pares, list)
        self.assertLessEqual(len(pares), 5)

    def test_pares_tem_chaves_corretas(self):
        """Cada par deve conter as chaves obrigatórias."""
        pares = self.corr.pares_mais_correlacionados(n=3)
        for par in pares:
            for chave in ("var1", "var2", "r", "r_abs", "interpretacao"):
                self.assertIn(chave, par, f"Chave '{chave}' ausente.")

    def test_pares_ordenados_por_r_abs_decrescente(self):
        """Os pares devem estar ordenados por |r| decrescente."""
        pares = self.corr.pares_mais_correlacionados(n=10)
        r_abs_valores = [p["r_abs"] for p in pares]
        self.assertEqual(
            r_abs_valores,
            sorted(r_abs_valores, reverse=True),
            "Pares devem estar ordenados por |r| decrescente.",
        )

    def test_correlacoes_com_alvo_retorna_lista(self):
        """correlacoes_com_alvo() deve retornar uma lista para cada alvo válido."""
        for alvo in COLUNAS_ALVO:
            resultado = self.corr.correlacoes_com_alvo(alvo)
            self.assertIsInstance(resultado, list)
            self.assertGreater(len(resultado), 0)

    def test_correlacoes_com_alvo_nao_inclui_o_proprio_alvo(self):
        """A lista de correlações com o alvo não deve incluir o alvo consigo mesmo."""
        alvo = "propensao_contratacao"
        resultado = self.corr.correlacoes_com_alvo(alvo)
        variaveis = [p["variavel"] for p in resultado]
        self.assertNotIn(alvo, variaveis)

    def test_correlacoes_com_alvo_invalido_levanta_excecao(self):
        """Alvo não presente nas colunas deve lançar ValueError."""
        with self.assertRaises(ValueError):
            self.corr.correlacoes_com_alvo("coluna_inexistente")

    def test_dataframe_vazio_levanta_excecao(self):
        """DataFrame vazio deve lançar ValueError."""
        with self.assertRaises(ValueError):
            AnalisadorCorrelacao(pd.DataFrame())

    def test_menos_de_duas_colunas_levanta_excecao(self):
        """Menos de 2 colunas numéricas válidas deve lançar ValueError."""
        df_uma_coluna = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        with self.assertRaises(ValueError):
            AnalisadorCorrelacao(df_uma_coluna, colunas=["x"])

    def test_cache_retorna_mesmo_dataframe(self):
        """Segunda chamada a calcular_matriz() deve retornar o mesmo objeto."""
        m1 = self.corr.calcular_matriz()
        m2 = self.corr.calcular_matriz()
        self.assertIs(m1, m2)

    def test_obter_correlacao_par_invalido_levanta_excecao(self):
        """Par com variável inexistente deve lançar ValueError."""
        with self.assertRaises(ValueError):
            self.corr.obter_correlacao_par("propensao_contratacao", "col_inexistente")

    def test_interpretacao_correlacao_forte(self):
        """
        Correlação perfeita (r=1.0) deve ser interpretada como 'Perfeita Positiva'.
        Usa obter_correlacao_par() pois pares_mais_correlacionados() exclui
        por padrão correlações com |r|≥1.0 (diagonal e colunas duplicadas).
        """
        df_teste = pd.DataFrame({
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "b": [2.0, 4.0, 6.0, 8.0, 10.0],  # escala de 'a' × 2 → r=1.0
        })
        corr = AnalisadorCorrelacao(df_teste, colunas=["a", "b"])
        r = corr.obter_correlacao_par("a", "b")
        # Verifica o valor e a interpretação diretamente
        self.assertAlmostEqual(abs(r), 1.0, places=10)
        interpretacao = corr._interpretar_correlacao(r)
        self.assertIn("Perfeita", interpretacao)

    def test_seguros_correlacionados_com_propensao(self):
        """
        Pela construção do gerador, quantidade_seguros_ativos deve ter
        correlação positiva não nula com propensao_contratacao.
        """
        r = self.corr.obter_correlacao_par(
            "quantidade_seguros_ativos", "propensao_contratacao"
        )
        self.assertGreater(r, 0.0, "seguros devem ter correlação positiva com propensão.")

    def test_seguros_correlacionados_negativamente_com_churn(self):
        """
        Pela construção do gerador, quantidade_seguros_ativos deve ter
        correlação NEGATIVA com risco_churn (mais seguros = menos churn).
        """
        r = self.corr.obter_correlacao_par(
            "quantidade_seguros_ativos", "risco_churn"
        )
        self.assertLess(r, 0.0, "seguros devem ter correlação negativa com churn.")


# ============================================================
# Ponto de entrada
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
