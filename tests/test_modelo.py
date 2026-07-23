# -*- coding: utf-8 -*-
"""
test_modelo.py — Testes da Regressão Linear Múltipla Manual
============================================================
Valida a classe RegressaoLinearMultiplaManual do módulo modelo.py:
    - Equação normal via pseudoinversa
    - Treinamento com dados sintéticos e verificação dos coeficientes
    - Previsão (prever e prever_um)
    - Propriedades (intercepto, coeficientes)
    - Serialização/desserialização (obter_parametros / de_parametros)
    - Tratamento de entradas inválidas

Execução:
    python tests/test_modelo.py
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gerador_base import GeradorBaseSintetica
from predicao import PreparadorDados
from modelo import RegressaoLinearMultiplaManual


# ============================================================
# Helpers compartilhados
# ============================================================

def _treinar_modelo_simples() -> tuple[RegressaoLinearMultiplaManual, np.ndarray, np.ndarray]:
    """
    Cria um modelo treinado em dados sintéticos simples com relação
    linear exata: y = 2.0 + 3.0*x1 - 1.5*x2
    Usado para verificar a exatidão matemática dos coeficientes.
    """
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 2))
    # Relação linear exata sem ruído — o modelo deve recuperar esses coeficientes
    y = 2.0 + 3.0 * X[:, 0] - 1.5 * X[:, 1]
    modelo = RegressaoLinearMultiplaManual("y_sintetico")
    modelo.treinar(X, y)
    return modelo, X, y


def _treinar_modelo_real(semente: int = 42, n: int = 300) -> tuple[
    RegressaoLinearMultiplaManual, dict
]:
    """
    Treina um modelo no DataFrame sintético de seguros (gerador_base).
    Retorna o modelo treinado e o resultado do preparador.
    """
    df = GeradorBaseSintetica(semente=semente).gerar(n)
    prep = PreparadorDados(semente=semente)
    res = prep.preparar(df, alvo="propensao_contratacao")
    modelo = RegressaoLinearMultiplaManual("propensao_contratacao")
    modelo.treinar(
        res["X_treino"],
        res["y_treino"],
        nomes_features=res["colunas_preditoras"],
    )
    return modelo, res


# ============================================================
# Classe 1 — Exatidão Matemática dos Coeficientes
# ============================================================

class TestExatidaoCoeficientes(unittest.TestCase):
    """
    Verifica que a equação normal recupera exatamente os coeficientes
    de uma relação linear sem ruído.
    """

    def setUp(self):
        self.modelo, self.X, self.y = _treinar_modelo_simples()

    def test_intercepto_correto(self):
        """
        Com relação linear exata y = 2.0 + 3.0*x1 - 1.5*x2,
        o intercepto deve ser ≈ 2.0.
        """
        self.assertAlmostEqual(self.modelo.intercepto, 2.0, places=8)

    def test_coeficiente_x1_correto(self):
        """β₁ (coef. de x1) deve ser ≈ 3.0."""
        self.assertAlmostEqual(self.modelo.coeficientes[0], 3.0, places=8)

    def test_coeficiente_x2_correto(self):
        """β₂ (coef. de x2) deve ser ≈ -1.5."""
        self.assertAlmostEqual(self.modelo.coeficientes[1], -1.5, places=8)

    def test_coeficientes_completos_shape(self):
        """coeficientes_completos deve ter shape (p+1,) = (3,)."""
        self.assertEqual(self.modelo.coeficientes_completos.shape, (3,))

    def test_previsao_perfeita_sem_ruido(self):
        """
        Com relação linear exata, as previsões no treino devem ser
        idênticas aos valores reais (R² = 1.0).
        """
        y_prev = self.modelo.prever(self.X)
        np.testing.assert_array_almost_equal(y_prev, self.y, decimal=8)

    def test_modelo_unidimensional(self):
        """
        Relação linear simples y = 5 + 2x deve ser recuperada
        com uma única feature.
        """
        x = np.linspace(0, 10, 50).reshape(-1, 1)
        y = 5.0 + 2.0 * x.flatten()
        m = RegressaoLinearMultiplaManual()
        m.treinar(x, y)
        self.assertAlmostEqual(m.intercepto, 5.0, places=7)
        self.assertAlmostEqual(m.coeficientes[0], 2.0, places=7)


# ============================================================
# Classe 2 — Propriedades e Estado do Modelo
# ============================================================

class TestPropriedadesModelo(unittest.TestCase):
    """
    Testa as propriedades, estado e comportamento antes/depois do treino.
    """

    def test_nao_treinado_no_inicio(self):
        """Modelo recém-criado não deve estar treinado."""
        m = RegressaoLinearMultiplaManual()
        self.assertFalse(m.treinado)

    def test_treinado_apos_treinar(self):
        """Após treinar(), treinado deve ser True."""
        m, _, _ = _treinar_modelo_simples()
        self.assertTrue(m.treinado)

    def test_intercepto_antes_de_treinar_levanta_excecao(self):
        """Acessar intercepto antes de treinar deve lançar ValueError."""
        m = RegressaoLinearMultiplaManual()
        with self.assertRaises(ValueError):
            _ = m.intercepto

    def test_coeficientes_antes_de_treinar_levanta_excecao(self):
        """Acessar coeficientes antes de treinar deve lançar ValueError."""
        m = RegressaoLinearMultiplaManual()
        with self.assertRaises(ValueError):
            _ = m.coeficientes

    def test_prever_antes_de_treinar_levanta_excecao(self):
        """prever() antes de treinar() deve lançar ValueError."""
        m = RegressaoLinearMultiplaManual()
        with self.assertRaises(ValueError):
            m.prever(np.ones((5, 2)))

    def test_treinar_retorna_self(self):
        """treinar() deve retornar a própria instância (encadeamento)."""
        m = RegressaoLinearMultiplaManual()
        X = np.random.default_rng(1).standard_normal((20, 2))
        y = X[:, 0] * 2.0
        resultado = m.treinar(X, y)
        self.assertIs(resultado, m)

    def test_coeficientes_sao_copia(self):
        """coeficientes deve retornar cópia (mutação não afeta o modelo)."""
        m, _, _ = _treinar_modelo_simples()
        coefs = m.coeficientes
        valor_original = float(coefs[0])
        coefs[0] = 999.0  # Mutação na cópia
        self.assertAlmostEqual(m.coeficientes[0], valor_original, places=10)


# ============================================================
# Classe 3 — Previsão
# ============================================================

class TestPrevisao(unittest.TestCase):
    """Valida os métodos de previsão prever() e prever_um()."""

    def setUp(self):
        self.modelo, self.X, self.y = _treinar_modelo_simples()

    def test_prever_retorna_ndarray(self):
        """prever() deve retornar um np.ndarray."""
        resultado = self.modelo.prever(self.X[:5])
        self.assertIsInstance(resultado, np.ndarray)

    def test_prever_shape_correto(self):
        """prever() deve retornar array 1D com n elementos."""
        n = 15
        resultado = self.modelo.prever(self.X[:n])
        self.assertEqual(resultado.shape, (n,))

    def test_prever_um_retorna_float(self):
        """prever_um() deve retornar um float."""
        resultado = self.modelo.prever_um(self.X[0])
        self.assertIsInstance(resultado, float)

    def test_prever_um_consistente_com_prever(self):
        """prever_um(x) deve igualar prever(x.reshape(1,-1))[0]."""
        x = self.X[5]
        p1 = self.modelo.prever_um(x)
        p2 = float(self.modelo.prever(x.reshape(1, -1))[0])
        self.assertAlmostEqual(p1, p2, places=10)

    def test_prever_com_numero_errado_de_features(self):
        """prever() com número errado de colunas deve lançar ValueError."""
        X_errado = np.ones((5, 10))  # Treino usou 2 features
        with self.assertRaises(ValueError):
            self.modelo.prever(X_errado)

    def test_prever_com_nan_levanta_excecao(self):
        """prever() com NaN deve lançar ValueError."""
        X_nan = self.X[:5].copy()
        X_nan[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            self.modelo.prever(X_nan)

    def test_prever_vetor_1d_em_prever_um(self):
        """prever_um() deve aceitar vetor 1D (shape (p,))."""
        x_1d = self.X[0]  # shape (2,)
        resultado = self.modelo.prever_um(x_1d)
        self.assertIsInstance(resultado, float)

    def test_prever_vetor_2d_em_prever_um(self):
        """prever_um() deve aceitar vetor 2D com uma linha (shape (1, p))."""
        x_2d = self.X[0:1]  # shape (1, 2)
        resultado = self.modelo.prever_um(x_2d)
        self.assertIsInstance(resultado, float)


# ============================================================
# Classe 4 — Validação de Entradas de Treino
# ============================================================

class TestValidacaoTreino(unittest.TestCase):
    """Verifica que entradas inválidas no treino são rejeitadas."""

    def test_x_1d_levanta_excecao(self):
        """X deve ser 2D. Array 1D deve lançar ValueError."""
        m = RegressaoLinearMultiplaManual()
        with self.assertRaises(ValueError):
            m.treinar(np.ones(10), np.ones(10))

    def test_n_diferente_entre_x_e_y(self):
        """n_samples incompatíveis entre X e y devem lançar ValueError."""
        m = RegressaoLinearMultiplaManual()
        with self.assertRaises(ValueError):
            m.treinar(np.ones((20, 3)), np.ones(15))

    def test_dados_insuficientes_levanta_excecao(self):
        """
        n < p+2 amostras para estimar p+1 coeficientes deve lançar ValueError.
        Com p=5 features, precisamos de ao menos 7 amostras.
        """
        m = RegressaoLinearMultiplaManual()
        with self.assertRaises(ValueError):
            m.treinar(np.ones((4, 5)), np.ones(4))  # 4 amostras, 5 features

    def test_x_com_nan_levanta_excecao(self):
        """X com NaN deve lançar ValueError."""
        m = RegressaoLinearMultiplaManual()
        X = np.ones((20, 2))
        X[5, 1] = float("nan")
        with self.assertRaises(ValueError):
            m.treinar(X, np.ones(20))

    def test_x_com_inf_levanta_excecao(self):
        """X com Inf deve lançar ValueError."""
        m = RegressaoLinearMultiplaManual()
        X = np.ones((20, 2))
        X[3, 0] = float("inf")
        with self.assertRaises(ValueError):
            m.treinar(X, np.ones(20))


# ============================================================
# Classe 5 — Integração com dados de seguros
# ============================================================

class TestIntegracaoSeguros(unittest.TestCase):
    """
    Testa o modelo em um fluxo completo com dados de seguros gerados.
    Não verifica valores exatos de métricas (dependem da semente),
    mas verifica restrições de qualidade e sanidade.
    """

    @classmethod
    def setUpClass(cls):
        cls.modelo, cls.res = _treinar_modelo_real(semente=42, n=300)

    def test_modelo_treinado_apos_fluxo_completo(self):
        """O modelo deve estar treinado após o fluxo completo."""
        self.assertTrue(self.modelo.treinado)

    def test_numero_de_coeficientes_correto(self):
        """
        O modelo deve ter exatamente n_features coeficientes (sem intercepto).
        Com 9 preditoras, coeficientes.shape deve ser (9,).
        """
        n_features = len(self.res["colunas_preditoras"])
        self.assertEqual(self.modelo.coeficientes.shape, (n_features,))

    def test_previsoes_no_teste_sao_finitas(self):
        """As previsões no conjunto de teste não devem conter NaN ou Inf."""
        y_prev = self.modelo.prever(self.res["X_teste"])
        self.assertTrue(np.all(np.isfinite(y_prev)))

    def test_previsoes_no_treino_sao_finitas(self):
        """As previsões no conjunto de treino não devem conter NaN ou Inf."""
        y_prev = self.modelo.prever(self.res["X_treino"])
        self.assertTrue(np.all(np.isfinite(y_prev)))

    def test_r2_no_treino_maior_que_zero(self):
        """
        Um modelo minimamente adequado deve ter R² > 0 no conjunto de treino.
        Isso significa que o modelo é melhor do que prever sempre a média.
        """
        y_prev = self.modelo.prever(self.res["X_treino"])
        metricas = self.modelo.calcular_metricas(self.res["y_treino"], y_prev)
        self.assertGreater(
            metricas["r2"], 0.0,
            "R² no treino deve ser > 0 (modelo melhor que a média).",
        )

    def test_r2_entre_menos_infinito_e_um(self):
        """R² deve ser ≤ 1.0 (previsão perfeita = 1.0)."""
        y_prev = self.modelo.prever(self.res["X_teste"])
        metricas = self.modelo.calcular_metricas(self.res["y_teste"], y_prev)
        self.assertLessEqual(metricas["r2"], 1.0)

    def test_mae_menor_que_amplitude_do_alvo(self):
        """
        O MAE deve ser menor que a amplitude total do alvo.
        Se o MAE exceder a amplitude, o modelo é pior do que aleatório.
        """
        y_teste = self.res["y_teste"]
        y_prev = self.modelo.prever(self.res["X_teste"])
        metricas = self.modelo.calcular_metricas(y_teste, y_prev)
        amplitude = float(np.max(y_teste) - np.min(y_teste))
        self.assertLess(metricas["mae"], amplitude)

    def test_resumo_retorna_string(self):
        """resumo() deve retornar uma string não-vazia."""
        texto = self.modelo.resumo()
        self.assertIsInstance(texto, str)
        self.assertGreater(len(texto), 50)

    def test_resumo_contem_intercepto(self):
        """resumo() deve mencionar o intercepto."""
        texto = self.modelo.resumo()
        self.assertIn("β₀", texto)


# ============================================================
# Classe 6 — Serialização e Reconstrução
# ============================================================

class TestSerializacao(unittest.TestCase):
    """
    Testa obter_parametros() e de_parametros() para garantir que
    um modelo pode ser salvo e reconstruído com os mesmos coeficientes.
    """

    def setUp(self):
        self.modelo, self.X, self.y = _treinar_modelo_simples()

    def test_obter_parametros_retorna_dicionario(self):
        """obter_parametros() deve retornar um dicionário."""
        params = self.modelo.obter_parametros()
        self.assertIsInstance(params, dict)

    def test_parametros_tem_chaves_obrigatorias(self):
        """Dicionário de parâmetros deve ter as chaves obrigatórias."""
        params = self.modelo.obter_parametros()
        for chave in ("intercepto", "coeficientes", "n_features", "alvo"):
            self.assertIn(chave, params)

    def test_reconstrucao_preserva_intercepto(self):
        """Modelo reconstruído deve ter o mesmo intercepto."""
        params = self.modelo.obter_parametros()
        m2 = RegressaoLinearMultiplaManual.de_parametros(params)
        self.assertAlmostEqual(m2.intercepto, self.modelo.intercepto, places=10)

    def test_reconstrucao_preserva_coeficientes(self):
        """Modelo reconstruído deve ter os mesmos coeficientes."""
        params = self.modelo.obter_parametros()
        m2 = RegressaoLinearMultiplaManual.de_parametros(params)
        np.testing.assert_array_almost_equal(
            m2.coeficientes, self.modelo.coeficientes, decimal=10
        )

    def test_reconstrucao_preserva_previsoes(self):
        """Previsões do modelo reconstruído devem igualar as originais."""
        params = self.modelo.obter_parametros()
        m2 = RegressaoLinearMultiplaManual.de_parametros(params)
        y_orig = self.modelo.prever(self.X[:10])
        y_recons = m2.prever(self.X[:10])
        np.testing.assert_array_almost_equal(y_orig, y_recons, decimal=10)

    def test_reconstrucao_modelo_treinado(self):
        """Modelo reconstruído deve reportar treinado=True."""
        params = self.modelo.obter_parametros()
        m2 = RegressaoLinearMultiplaManual.de_parametros(params)
        self.assertTrue(m2.treinado)

    def test_obter_parametros_sem_treinar_levanta_excecao(self):
        """obter_parametros() sem treinar deve lançar ValueError."""
        m = RegressaoLinearMultiplaManual()
        with self.assertRaises(ValueError):
            m.obter_parametros()

    def test_de_parametros_chave_ausente_levanta_excecao(self):
        """de_parametros() com chave ausente deve lançar KeyError."""
        params = self.modelo.obter_parametros()
        del params["intercepto"]
        with self.assertRaises(KeyError):
            RegressaoLinearMultiplaManual.de_parametros(params)


# ============================================================
# Ponto de entrada
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
