# -*- coding: utf-8 -*-
"""
test_predicao.py — Testes da Preparação de Dados (PreparadorDados)
===================================================================
Valida o módulo predicao.py com foco em:
    - Pipeline de preparação completo e correto
    - Saída do método preparar() com todas as chaves e shapes esperados
    - Valores dos arrays gerados
    - Compatibilidade com o gerador_base.py (integração)

Nota: GeradorPrevisao (Etapa 5) não é testado aqui.

Execução:
    python tests/test_predicao.py
"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gerador_base import GeradorBaseSintetica
from predicao import PreparadorDados, COLUNAS_PREDITORAS, COLUNAS_ALVO_VALIDAS


def _gerar_df(quantidade: int = 100, semente: int = 42) -> pd.DataFrame:
    return GeradorBaseSintetica(semente=semente).gerar(quantidade)


# ============================================================
# Classe 1 — Estrutura do resultado de preparar()
# ============================================================

class TestEstruturaResultado(unittest.TestCase):
    """
    Verifica que o dicionário retornado por preparar() contém
    todas as chaves esperadas com os tipos corretos.
    """

    @classmethod
    def setUpClass(cls):
        cls.df = _gerar_df(100)
        cls.prep = PreparadorDados(semente=42)
        cls.res = cls.prep.preparar(cls.df, alvo="propensao_contratacao")

    def test_chaves_obrigatorias_presentes(self):
        """Todas as chaves obrigatórias devem existir no dicionário resultado."""
        chaves = [
            "X_treino", "X_teste", "y_treino", "y_teste",
            "X_treino_bruto", "X_teste_bruto",
            "colunas_preditoras", "alvo",
            "params_normalizacao", "n_treino", "n_teste",
            "indices_treino", "indices_teste",
        ]
        for chave in chaves:
            self.assertIn(chave, self.res, f"Chave '{chave}' ausente no resultado.")

    def test_tipos_arrays_numpy(self):
        """X_treino, X_teste, y_treino, y_teste devem ser np.ndarray."""
        for chave in ("X_treino", "X_teste", "y_treino", "y_teste",
                      "X_treino_bruto", "X_teste_bruto"):
            self.assertIsInstance(
                self.res[chave], np.ndarray,
                f"'{chave}' deve ser np.ndarray.",
            )

    def test_dtype_float(self):
        """Os arrays numéricos devem ter dtype float64."""
        for chave in ("X_treino", "X_teste", "y_treino", "y_teste"):
            self.assertTrue(
                np.issubdtype(self.res[chave].dtype, np.floating),
                f"'{chave}' deve ter dtype float.",
            )

    def test_colunas_preditoras_lista_de_strings(self):
        """colunas_preditoras deve ser uma lista de strings."""
        self.assertIsInstance(self.res["colunas_preditoras"], list)
        self.assertTrue(
            all(isinstance(c, str) for c in self.res["colunas_preditoras"])
        )

    def test_colunas_preditoras_conteudo(self):
        """As colunas preditoras devem corresponder ao padrão definido."""
        self.assertEqual(self.res["colunas_preditoras"], COLUNAS_PREDITORAS)

    def test_n_treino_e_n_teste_inteiros(self):
        """n_treino e n_teste devem ser inteiros."""
        self.assertIsInstance(self.res["n_treino"], int)
        self.assertIsInstance(self.res["n_teste"], int)

    def test_n_treino_maior_que_n_teste(self):
        """Com proporção de 20%, o treino deve ter mais amostras que o teste."""
        self.assertGreater(self.res["n_treino"], self.res["n_teste"])

    def test_obter_resultado_apos_preparar(self):
        """obter_resultado() deve retornar o mesmo dicionário de preparar()."""
        res_cache = self.prep.obter_resultado()
        # Verifica as chaves numéricas principais
        np.testing.assert_array_equal(
            self.res["y_treino"],
            res_cache["y_treino"],
        )



class TestIntegridadeDadosV2(unittest.TestCase):
    """
    Versão corrigida usando instâncias de instância em vez de setUpClass
    para evitar problema de referência de classe.
    """

    def setUp(self):
        self.df = _gerar_df(100)
        self.prep = PreparadorDados(semente=42)
        self.res = self.prep.preparar(self.df, alvo="propensao_contratacao")

    def test_y_treino_valores_correspondem_ao_dataframe(self):
        """y_treino deve corresponder ao alvo nas linhas de indices_treino."""
        y_original = self.df["propensao_contratacao"].to_numpy(dtype=float)
        y_esperado = y_original[self.res["indices_treino"]]
        np.testing.assert_array_equal(self.res["y_treino"], y_esperado)

    def test_y_teste_valores_correspondem_ao_dataframe(self):
        """y_teste deve corresponder ao alvo nas linhas de indices_teste."""
        y_original = self.df["propensao_contratacao"].to_numpy(dtype=float)
        y_esperado = y_original[self.res["indices_teste"]]
        np.testing.assert_array_equal(self.res["y_teste"], y_esperado)

    def test_x_treino_bruto_corresponde_ao_dataframe(self):
        """X_treino_bruto deve refletir os dados originais sem transformação."""
        X_original = self.df[COLUNAS_PREDITORAS].to_numpy(dtype=float)
        X_esperado = X_original[self.res["indices_treino"]]
        np.testing.assert_array_equal(self.res["X_treino_bruto"], X_esperado)

    def test_x_teste_bruto_corresponde_ao_dataframe(self):
        """X_teste_bruto deve refletir os dados originais sem transformação."""
        X_original = self.df[COLUNAS_PREDITORAS].to_numpy(dtype=float)
        X_esperado = X_original[self.res["indices_teste"]]
        np.testing.assert_array_equal(self.res["X_teste_bruto"], X_esperado)

    def test_sem_nan_em_nenhum_array(self):
        """Nenhum array resultado deve conter NaN."""
        for chave in ("X_treino", "X_teste", "y_treino", "y_teste"):
            self.assertFalse(np.any(np.isnan(self.res[chave])))

    def test_sem_inf_em_nenhum_array(self):
        """Nenhum array resultado deve conter infinito."""
        for chave in ("X_treino", "X_teste", "y_treino", "y_teste"):
            self.assertFalse(np.any(np.isinf(self.res[chave])))


# ============================================================
# Ponto de entrada
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
