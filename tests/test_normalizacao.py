# -*- coding: utf-8 -*-
"""
test_normalizacao.py — Testes da Normalização e Divisão Treino/Teste
=====================================================================
Valida o módulo predicao.py (classe PreparadorDados) com foco em:
    - Ausência de vazamento de dados (data leakage)
    - Correta aplicação da normalização Z-score
    - Reprodutibilidade da divisão treino/teste
    - Proporções corretas de divisão
    - Tratamento de entradas inválidas

Execução:
    python tests/test_normalizacao.py
"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

# Adiciona o diretório raiz ao sys.path para importar os módulos do projeto
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gerador_base import GeradorBaseSintetica
from predicao import PreparadorDados, COLUNAS_PREDITORAS, COLUNAS_ALVO_VALIDAS


# ============================================================
# Fixture compartilhada entre todas as classes de teste
# ============================================================

def _gerar_df(quantidade: int = 100, semente: int = 42) -> pd.DataFrame:
    """Gera um DataFrame sintético para uso nos testes."""
    return GeradorBaseSintetica(semente=semente).gerar(quantidade)


# ============================================================
# Classe 1 — Divisão Treino/Teste
# ============================================================

class TestDivisaoTreinoTeste(unittest.TestCase):
    """
    Valida que a divisão treino/teste respeita a proporção configurada
    e que os conjuntos são disjuntos e cobrem todos os dados.
    """

    @classmethod
    def setUpClass(cls):
        cls.df = _gerar_df(100)
        cls.prep = PreparadorDados(proporcao_teste=0.20, semente=42)
        cls.res = cls.prep.preparar(cls.df, alvo="propensao_contratacao")

    def test_proporcao_treino_teste_correta(self):
        """n_treino + n_teste deve igualar o total de registros."""
        self.assertEqual(
            self.res["n_treino"] + self.res["n_teste"],
            len(self.df),
        )

    def test_proporcao_teste_aproximada(self):
        """O conjunto de teste deve ter ~20% dos dados (±2 amostras de tolerância)."""
        n_esperado = round(len(self.df) * 0.20)
        self.assertAlmostEqual(self.res["n_teste"], n_esperado, delta=2)

    def test_indices_treino_e_teste_sao_disjuntos(self):
        """Nenhum índice deve aparecer simultaneamente em treino e teste."""
        idx_treino = set(self.res["indices_treino"])
        idx_teste = set(self.res["indices_teste"])
        self.assertEqual(len(idx_treino & idx_teste), 0)

    def test_indices_cobrem_todos_os_dados(self):
        """A união de treino e teste deve cobrir exatamente todos os índices."""
        idx_todos = set(self.res["indices_treino"]) | set(self.res["indices_teste"])
        self.assertEqual(idx_todos, set(range(len(self.df))))

    def test_shapes_x_treino_e_teste(self):
        """
        X_treino e X_teste devem ter o número correto de linhas e colunas.
        Número de colunas = len(COLUNAS_PREDITORAS).
        """
        n_features = len(COLUNAS_PREDITORAS)
        self.assertEqual(self.res["X_treino"].shape, (self.res["n_treino"], n_features))
        self.assertEqual(self.res["X_teste"].shape, (self.res["n_teste"], n_features))

    def test_shapes_y_treino_e_teste(self):
        """y_treino e y_teste devem ser arrays 1D com o número correto de elementos."""
        self.assertEqual(self.res["y_treino"].shape, (self.res["n_treino"],))
        self.assertEqual(self.res["y_teste"].shape, (self.res["n_teste"],))

    def test_reproducibilidade_mesma_semente(self):
        """
        Duas chamadas com a mesma semente devem produzir partições idênticas.
        Garante que os experimentos são reprodutíveis.
        """
        prep2 = PreparadorDados(proporcao_teste=0.20, semente=42)
        res2 = prep2.preparar(self.df, alvo="propensao_contratacao")
        np.testing.assert_array_equal(
            self.res["indices_treino"],
            res2["indices_treino"],
            err_msg="Índices de treino devem ser idênticos com a mesma semente.",
        )
        np.testing.assert_array_equal(
            self.res["indices_teste"],
            res2["indices_teste"],
            err_msg="Índices de teste devem ser idênticos com a mesma semente.",
        )

    def test_sementes_diferentes_geram_particoes_diferentes(self):
        """Sementes distintas devem produzir partições distintas."""
        prep2 = PreparadorDados(proporcao_teste=0.20, semente=999)
        res2 = prep2.preparar(self.df, alvo="propensao_contratacao")
        # Ao menos alguns índices devem diferir
        self.assertFalse(
            np.array_equal(self.res["indices_treino"], res2["indices_treino"]),
            "Sementes diferentes devem produzir partições diferentes.",
        )

    def test_proporao_personalizada(self):
        """Proporção de teste de 0.30 deve resultar em ~30% de teste."""
        prep = PreparadorDados(proporcao_teste=0.30, semente=42)
        res = prep.preparar(self.df, alvo="propensao_contratacao")
        n_esperado = round(len(self.df) * 0.30)
        self.assertAlmostEqual(res["n_teste"], n_esperado, delta=2)


# ============================================================
# Classe 2 — Normalização Z-score e Anti-Leakage
# ============================================================

class TestNormalizacaoZScore(unittest.TestCase):
    """
    Valida que a normalização Z-score é aplicada corretamente
    e que os parâmetros usados no teste vêm EXCLUSIVAMENTE do treino.
    """

    @classmethod
    def setUpClass(cls):
        cls.df = _gerar_df(200)
        cls.prep = PreparadorDados(proporcao_teste=0.20, semente=42)
        cls.res = cls.prep.preparar(cls.df, alvo="propensao_contratacao")

    def test_media_do_treino_normalizado_proxima_de_zero(self):
        """
        A média de cada coluna em X_treino deve ser muito próxima de 0
        após normalização Z-score (tolerância: 1e-10).
        """
        medias = np.mean(self.res["X_treino"], axis=0)
        np.testing.assert_array_almost_equal(
            medias,
            np.zeros(len(COLUNAS_PREDITORAS)),
            decimal=10,
            err_msg="Médias do treino normalizado devem ser ~0.",
        )

    def test_desvio_padrao_do_treino_normalizado_proximo_de_um(self):
        """
        O desvio-padrão de cada coluna em X_treino deve ser muito próximo de 1
        após normalização Z-score (tolerância: 1e-10).
        Colunas constantes (desvio original = 0) são excluídas desta verificação.
        """
        desvios = np.std(self.res["X_treino"], axis=0, ddof=0)
        params = self.res["params_normalizacao"]

        # Identifica colunas que NÃO eram constantes no treino
        colunas_variadas = params["desvios"] > 1e-10

        np.testing.assert_array_almost_equal(
            desvios[colunas_variadas],
            np.ones(int(np.sum(colunas_variadas))),
            decimal=10,
            err_msg="Desvios do treino normalizado devem ser ~1 para colunas variáveis.",
        )

    def test_media_do_teste_nao_e_exatamente_zero(self):
        """
        A média do teste normalizado NÃO deve ser exatamente 0 em todas as colunas.
        Isso comprova que os parâmetros vieram do treino (não do teste).
        Se fosse zero exato, seria indício de data leakage.
        """
        medias_teste = np.mean(self.res["X_teste"], axis=0)
        # Basta que ao menos uma coluna tenha média diferente de zero
        self.assertFalse(
            np.allclose(medias_teste, 0, atol=1e-10),
            "Médias do teste normalizado não devem ser todas ~0. "
            "Isso indicaria data leakage (normalização com parâmetros do teste).",
        )

    def test_normalizacao_usa_parametros_do_treino(self):
        """
        Verifica matematicamente que X_treino = (X_treino_bruto - medias) / desvios
        usando EXCLUSIVAMENTE os parâmetros armazenados (do treino).
        """
        params = self.res["params_normalizacao"]
        X_bruto = self.res["X_treino_bruto"]
        X_norm_esperado = (X_bruto - params["medias"]) / params["desvios"]

        np.testing.assert_array_almost_equal(
            self.res["X_treino"],
            X_norm_esperado,
            decimal=10,
            err_msg="X_treino deve ser exatamente (X_bruto - medias_treino) / desvios_treino.",
        )

    def test_normalizacao_teste_usa_parametros_do_treino(self):
        """
        Verifica que X_teste foi normalizado com os parâmetros do TREINO
        (não com a média e desvio do próprio teste — isso seria data leakage).
        """
        params = self.res["params_normalizacao"]
        X_bruto_teste = self.res["X_teste_bruto"]
        X_teste_esperado = (X_bruto_teste - params["medias"]) / params["desvios"]

        np.testing.assert_array_almost_equal(
            self.res["X_teste"],
            X_teste_esperado,
            decimal=10,
            err_msg="X_teste deve ser normalizado com parâmetros do treino (anti-leakage).",
        )

    def test_params_normalizacao_tem_chaves_corretas(self):
        """O dicionário de parâmetros deve conter as chaves obrigatórias."""
        params = self.res["params_normalizacao"]
        for chave in ("medias", "desvios", "colunas"):
            self.assertIn(chave, params, f"Chave '{chave}' ausente nos parâmetros.")

    def test_params_normalizacao_shape_correto(self):
        """Médias e desvios devem ter shape (n_features,)."""
        params = self.res["params_normalizacao"]
        n_features = len(COLUNAS_PREDITORAS)
        self.assertEqual(params["medias"].shape, (n_features,))
        self.assertEqual(params["desvios"].shape, (n_features,))

    def test_desvios_constantes_substituidos_por_um(self):
        """
        Se uma coluna preditora for constante no treino (desvio = 0),
        o desvio armazenado deve ser 1.0 para evitar divisão por zero.
        Testa isso com um DataFrame artificial com coluna constante.
        """
        # Cria DataFrame artificial com coluna constante
        df_artificial = _gerar_df(50)
        # Força 'tempo_emprego' a ser constante (todos = 5)
        df_artificial = df_artificial.copy()
        df_artificial["tempo_emprego"] = 5.0

        prep = PreparadorDados(proporcao_teste=0.20, semente=42)
        res = prep.preparar(df_artificial, alvo="propensao_contratacao")

        params = res["params_normalizacao"]
        idx_tempo = COLUNAS_PREDITORAS.index("tempo_emprego")

        # O desvio da coluna constante deve ter sido substituído por 1.0
        self.assertAlmostEqual(
            params["desvios"][idx_tempo], 1.0, places=10,
            msg="Coluna constante deve ter desvio 1.0 para evitar divisão por zero.",
        )


# ============================================================
# Classe 3 — Validação de Entradas
# ============================================================

class TestValidacaoEntradas(unittest.TestCase):
    """
    Verifica que PreparadorDados lança exceções adequadas para entradas inválidas.
    """

    def setUp(self):
        self.df = _gerar_df(100)
        self.prep = PreparadorDados()

    def test_proporcao_teste_invalida_levanta_excecao(self):
        """Proporção fora de (0.05, 0.50) deve lançar ValueError."""
        with self.assertRaises(ValueError):
            PreparadorDados(proporcao_teste=0.60)

        with self.assertRaises(ValueError):
            PreparadorDados(proporcao_teste=0.02)

    def test_dataframe_vazio_levanta_excecao(self):
        """DataFrame vazio deve lançar ValueError."""
        with self.assertRaises(ValueError):
            self.prep.preparar(pd.DataFrame(), alvo="propensao_contratacao")

    def test_alvo_invalido_levanta_excecao(self):
        """Alvo fora de COLUNAS_ALVO_VALIDAS deve lançar ValueError."""
        with self.assertRaises(ValueError):
            self.prep.preparar(self.df, alvo="coluna_inexistente")

    def test_coluna_preditora_ausente_levanta_excecao(self):
        """Coluna preditora ausente no DataFrame deve lançar ValueError."""
        with self.assertRaises(ValueError):
            self.prep.preparar(
                self.df,
                alvo="propensao_contratacao",
                colunas_preditoras=["coluna_que_nao_existe"],
            )

    def test_obter_resultado_sem_preparar_levanta_excecao(self):
        """obter_resultado() sem preparar() deve lançar ValueError."""
        prep_novo = PreparadorDados()
        with self.assertRaises(ValueError):
            prep_novo.obter_resultado()

    def test_normalizar_novo_registro_sem_preparar_levanta_excecao(self):
        """normalizar_novo_registro() sem preparar() deve lançar ValueError."""
        prep_novo = PreparadorDados()
        with self.assertRaises(ValueError):
            prep_novo.normalizar_novo_registro({"idade": 35})

    def test_normalizar_novo_registro_com_colunas_ausentes(self):
        """Registro sem todas as colunas preditoras deve lançar ValueError."""
        self.prep.preparar(self.df, alvo="propensao_contratacao")
        # Registro incompleto (falta a maioria das colunas)
        with self.assertRaises(ValueError):
            self.prep.normalizar_novo_registro({"idade": 35})


# ============================================================
# Classe 4 — Todos os Alvos e Preditoras
# ============================================================

class TestTodosOsAlvos(unittest.TestCase):
    """
    Garante que o preparador funciona com todos os alvos válidos.
    """

    @classmethod
    def setUpClass(cls):
        cls.df = _gerar_df(100)

    def test_preparar_funciona_com_propensao(self):
        """Deve funcionar com alvo propensao_contratacao."""
        prep = PreparadorDados(semente=42)
        res = prep.preparar(self.df, alvo="propensao_contratacao")
        self.assertEqual(res["alvo"], "propensao_contratacao")
        self.assertIsNotNone(res["X_treino"])

    def test_preparar_funciona_com_permanencia(self):
        """Deve funcionar com alvo permanencia_estimada."""
        prep = PreparadorDados(semente=42)
        res = prep.preparar(self.df, alvo="permanencia_estimada")
        self.assertEqual(res["alvo"], "permanencia_estimada")
        self.assertIsNotNone(res["X_treino"])

    def test_preparar_funciona_com_churn(self):
        """Deve funcionar com alvo risco_churn."""
        prep = PreparadorDados(semente=42)
        res = prep.preparar(self.df, alvo="risco_churn")
        self.assertEqual(res["alvo"], "risco_churn")
        self.assertIsNotNone(res["X_treino"])

    def test_resultado_retorna_alvo_correto(self):
        """O campo 'alvo' no resultado deve refletir o alvo solicitado."""
        for alvo in COLUNAS_ALVO_VALIDAS:
            prep = PreparadorDados(semente=42)
            res = prep.preparar(self.df, alvo=alvo)
            self.assertEqual(res["alvo"], alvo)

    def test_normalizar_novo_registro_retorna_shape_correto(self):
        """normalizar_novo_registro deve retornar array 1D com n_features elementos."""
        prep = PreparadorDados(semente=42)
        prep.preparar(self.df, alvo="propensao_contratacao")

        # Cria um registro com os valores corretos de todas as colunas
        registro = {col: 0.0 for col in COLUNAS_PREDITORAS}
        resultado = prep.normalizar_novo_registro(registro)

        self.assertEqual(resultado.shape, (len(COLUNAS_PREDITORAS),))

    def test_colunas_preditoras_no_resultado(self):
        """O resultado deve incluir a lista de colunas preditoras usadas."""
        prep = PreparadorDados(semente=42)
        res = prep.preparar(self.df, alvo="propensao_contratacao")
        self.assertEqual(res["colunas_preditoras"], COLUNAS_PREDITORAS)


# ============================================================
# Ponto de entrada
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
