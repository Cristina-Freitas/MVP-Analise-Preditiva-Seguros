# -*- coding: utf-8 -*-
"""
test_metricas.py — Testes das Métricas de Regressão
====================================================
Valida a correção matemática das métricas calculadas por
RegressaoLinearMultiplaManual.calcular_metricas():
    - MAE (Erro Absoluto Médio)
    - MSE (Erro Quadrático Médio)
    - RMSE (Raiz do MSE)
    - R² (Coeficiente de Determinação)

Inclui casos extremos:
    - Previsão perfeita (erro = 0, R² = 1)
    - Previsão constante (modelo ingênuo)
    - R² negativo (modelo pior que a média)
    - Vetores com variância zero

Execução:
    python tests/test_metricas.py
"""

import os
import sys
import math
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modelo import RegressaoLinearMultiplaManual


# ============================================================
# Helper
# ============================================================

def _calcular_metricas(y_real: list, y_prev: list) -> dict:
    """Instancia um modelo treinado mínimo e delega calcular_metricas()."""
    # Treina em dados lineares simples para ter um modelo válido
    X = np.arange(1, len(y_real) + 1, dtype=float).reshape(-1, 1)
    y_treino = np.array(y_real, dtype=float)
    m = RegressaoLinearMultiplaManual()
    m.treinar(X, y_treino)
    return m.calcular_metricas(
        np.array(y_real, dtype=float),
        np.array(y_prev, dtype=float),
    )


# ============================================================
# Classe 1 — Correção Matemática
# ============================================================

class TestCorrecaoMatematica(unittest.TestCase):
    """
    Verifica os valores exatos das métricas contra cálculos manuais.
    """

    def test_mae_valores_conhecidos(self):
        """
        MAE de erros = [1, 2, 3] deve ser (1+2+3)/3 = 2.0.
        """
        y = [10.0, 10.0, 10.0]
        p = [11.0, 12.0, 13.0]  # erros absolutos: 1, 2, 3
        res = _calcular_metricas(y, p)
        self.assertAlmostEqual(res["mae"], 2.0, places=6)

    def test_mse_valores_conhecidos(self):
        """
        MSE de erros = [1, 2, 3] deve ser (1+4+9)/3 = 14/3 ≈ 4.6667.
        """
        y = [10.0, 10.0, 10.0]
        p = [11.0, 12.0, 13.0]
        res = _calcular_metricas(y, p)
        mse_esperado = (1**2 + 2**2 + 3**2) / 3
        self.assertAlmostEqual(res["mse"], mse_esperado, places=6)

    def test_rmse_e_raiz_do_mse(self):
        """RMSE deve ser exatamente √MSE."""
        y = [5.0, 6.0, 7.0, 8.0]
        p = [4.5, 6.5, 7.5, 8.5]
        res = _calcular_metricas(y, p)
        self.assertAlmostEqual(res["rmse"], math.sqrt(res["mse"]), places=10)

    def test_r2_perfeito(self):
        """
        Previsão perfeita (ŷ = y) deve produzir R² = 1.0.
        SS_res = 0, portanto R² = 1 - 0/SS_tot = 1.0.
        """
        y = [1.0, 2.0, 3.0, 4.0, 5.0]
        res = _calcular_metricas(y, y)  # Previsão perfeita
        self.assertAlmostEqual(res["r2"], 1.0, places=10)

    def test_r2_modelo_media(self):
        """
        Modelo que prevê sempre a média de y deve ter R² = 0.0.
        SS_res = SS_tot → R² = 1 - SS_tot/SS_tot = 0.0.
        """
        y = [1.0, 2.0, 3.0, 4.0, 5.0]
        media = sum(y) / len(y)
        p = [media] * len(y)
        res = _calcular_metricas(y, p)
        self.assertAlmostEqual(res["r2"], 0.0, places=6)

    def test_r2_negativo(self):
        """
        Modelo pior que a média deve ter R² < 0.
        Previsões invertidas (alto→baixo) causam SS_res > SS_tot.
        """
        y = [1.0, 2.0, 3.0, 4.0, 5.0]
        p = [5.0, 4.0, 3.0, 2.0, 1.0]  # Previsões invertidas
        res = _calcular_metricas(y, p)
        self.assertLess(res["r2"], 0.0)

    def test_mae_zero_em_previsao_perfeita(self):
        """MAE deve ser 0.0 quando ŷ = y."""
        y = [3.0, 5.0, 7.0]
        res = _calcular_metricas(y, y)
        self.assertAlmostEqual(res["mae"], 0.0, places=10)

    def test_mse_zero_em_previsao_perfeita(self):
        """MSE deve ser 0.0 quando ŷ = y."""
        y = [3.0, 5.0, 7.0]
        res = _calcular_metricas(y, y)
        self.assertAlmostEqual(res["mse"], 0.0, places=10)

    def test_mae_ignora_sinal_do_erro(self):
        """
        MAE usa valor absoluto: erros positivos e negativos iguais
        em magnitude devem produzir o mesmo MAE.
        """
        y = [10.0, 10.0, 10.0]
        p_pos = [11.0, 11.0, 11.0]   # erros +1
        p_neg = [9.0,  9.0,  9.0]    # erros -1
        res_pos = _calcular_metricas(y, p_pos)
        res_neg = _calcular_metricas(y, p_neg)
        self.assertAlmostEqual(res_pos["mae"], res_neg["mae"], places=10)

    def test_ss_res_calculado_corretamente(self):
        """SS_res = Σ(yi - ŷi)² deve ser calculado corretamente."""
        y = [1.0, 2.0, 3.0]
        p = [1.5, 2.5, 3.5]  # erros: 0.5, 0.5, 0.5
        res = _calcular_metricas(y, p)
        ss_res_esperado = 0.5**2 + 0.5**2 + 0.5**2
        self.assertAlmostEqual(res["ss_res"], ss_res_esperado, places=10)

    def test_ss_tot_calculado_corretamente(self):
        """SS_tot = Σ(yi - ȳ)² onde ȳ = média(y)."""
        y = [1.0, 2.0, 3.0]
        media = 2.0
        # Desvios: -1, 0, 1 → quadrados: 1, 0, 1 → SS_tot = 2
        res = _calcular_metricas(y, y)
        self.assertAlmostEqual(res["ss_tot"], 2.0, places=10)


# ============================================================
# Classe 2 — Estrutura do Dicionário de Métricas
# ============================================================

class TestEstruturaDicionario(unittest.TestCase):
    """Verifica que o dicionário retornado tem todas as chaves corretas."""

    def setUp(self):
        y = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.res = _calcular_metricas(y, y)

    def test_chaves_obrigatorias_presentes(self):
        """Todas as chaves obrigatórias devem existir."""
        for chave in ("mae", "mse", "rmse", "r2", "n", "ss_res", "ss_tot"):
            self.assertIn(chave, self.res, f"Chave '{chave}' ausente.")

    def test_n_correto(self):
        """'n' deve igualar o número de amostras avaliadas."""
        self.assertEqual(self.res["n"], 5)

    def test_mae_e_float(self):
        """MAE deve ser float."""
        self.assertIsInstance(self.res["mae"], float)

    def test_mse_e_float(self):
        """MSE deve ser float."""
        self.assertIsInstance(self.res["mse"], float)

    def test_rmse_e_float(self):
        """RMSE deve ser float."""
        self.assertIsInstance(self.res["rmse"], float)


# ============================================================
# Classe 3 — Restrições de Validade
# ============================================================

class TestRestricoesValidade(unittest.TestCase):
    """
    Valida propriedades matemáticas invariantes das métricas.
    """

    def setUp(self):
        rng = np.random.default_rng(7)
        n = 50
        X = rng.standard_normal((n, 3))
        y = 1.0 + 2.0 * X[:, 0] - 0.5 * X[:, 1] + rng.standard_normal(n) * 0.2
        self.m = RegressaoLinearMultiplaManual()
        self.m.treinar(X, y)
        self.y_real = y
        self.y_prev = self.m.prever(X)
        self.metricas = self.m.calcular_metricas(self.y_real, self.y_prev)

    def test_mae_nao_negativo(self):
        """MAE ≥ 0 sempre."""
        self.assertGreaterEqual(self.metricas["mae"], 0.0)

    def test_mse_nao_negativo(self):
        """MSE ≥ 0 sempre."""
        self.assertGreaterEqual(self.metricas["mse"], 0.0)

    def test_rmse_nao_negativo(self):
        """RMSE ≥ 0 sempre."""
        self.assertGreaterEqual(self.metricas["rmse"], 0.0)

    def test_rmse_maior_ou_igual_que_mae(self):
        """
        RMSE ≥ MAE sempre (RMSE penaliza erros grandes mais que MAE).
        Igualdade ocorre apenas quando todos os erros são idênticos.
        """
        self.assertGreaterEqual(self.metricas["rmse"], self.metricas["mae"])

    def test_r2_menor_ou_igual_a_um(self):
        """R² ≤ 1.0 sempre (previsão perfeita no treino = 1.0)."""
        self.assertLessEqual(self.metricas["r2"], 1.0)

    def test_ss_res_nao_negativo(self):
        """SS_res ≥ 0 (soma de quadrados não pode ser negativa)."""
        self.assertGreaterEqual(self.metricas["ss_res"], 0.0)

    def test_ss_tot_nao_negativo(self):
        """SS_tot ≥ 0."""
        self.assertGreaterEqual(self.metricas["ss_tot"], 0.0)


# ============================================================
# Classe 4 — Casos Extremos e Validação de Entradas
# ============================================================

class TestCasosExtremos(unittest.TestCase):
    """
    Valida o comportamento em condições extremas ou entradas inválidas.
    """

    def _modelo_valido(self) -> RegressaoLinearMultiplaManual:
        """Retorna um modelo treinado simples."""
        m = RegressaoLinearMultiplaManual()
        X = np.arange(1, 11, dtype=float).reshape(-1, 1)
        y = 2.0 * X.flatten()
        m.treinar(X, y)
        return m

    def test_shapes_incompativeis_levanta_excecao(self):
        """y_real e y_previsto com shapes diferentes devem lançar ValueError."""
        m = self._modelo_valido()
        y_real = np.array([1.0, 2.0, 3.0])
        y_prev = np.array([1.0, 2.0])
        with self.assertRaises(ValueError):
            m.calcular_metricas(y_real, y_prev)

    def test_y_com_nan_levanta_excecao(self):
        """y_real com NaN deve lançar ValueError."""
        m = self._modelo_valido()
        y = np.array([1.0, float("nan"), 3.0])
        with self.assertRaises(ValueError):
            m.calcular_metricas(y, y.copy())

    def test_y_previsto_com_inf_levanta_excecao(self):
        """y_previsto com Inf deve lançar ValueError."""
        m = self._modelo_valido()
        y_real = np.array([1.0, 2.0, 3.0])
        y_prev = np.array([1.0, float("inf"), 3.0])
        with self.assertRaises(ValueError):
            m.calcular_metricas(y_real, y_prev)

    def test_r2_none_quando_ss_tot_zero(self):
        """
        Quando todos os valores de y são iguais (SS_tot = 0),
        R² é matematicamente indefinido → deve retornar None.
        """
        m = self._modelo_valido()
        y_const = np.array([5.0, 5.0, 5.0, 5.0, 5.0])
        y_prev = np.array([5.0, 5.0, 5.0, 5.0, 5.0])
        res = m.calcular_metricas(y_const, y_prev)
        self.assertIsNone(res["r2"])

    def test_amostra_unica(self):
        """
        Com apenas 1 amostra, as métricas devem ser calculadas sem erro.
        MAE = MSE = RMSE = |erro|; R² é None (SS_tot = 0 com 1 amostra e mesma previsão).
        """
        m = self._modelo_valido()
        y_real = np.array([3.0])
        y_prev = np.array([4.0])
        res = m.calcular_metricas(y_real, y_prev)
        self.assertAlmostEqual(res["mae"], 1.0, places=10)
        self.assertAlmostEqual(res["mse"], 1.0, places=10)
        self.assertAlmostEqual(res["rmse"], 1.0, places=10)


# ============================================================
# Ponto de entrada
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
