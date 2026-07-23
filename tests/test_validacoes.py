# -*- coding: utf-8 -*-
"""
test_validacoes.py — Testes das Validações de Formulários
=========================================================
Valida o módulo validacoes.py com foco em:
    - Validação de inteiros e floats com limites
    - Validação dos parâmetros de geração de dados
    - Validação do formulário de novo cliente individual

Execução:
    python tests/test_validacoes.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from validacoes import (
    validar_inteiro,
    validar_float,
    validar_parametros_geracao,
    validar_formulario_cliente
)


class TestValidacoesBase(unittest.TestCase):
    """Testes unitários das funções básicas de conversão e limite."""

    def test_validar_inteiro_valido(self):
        ok, val, msg = validar_inteiro("42", "Teste", min_val=0, max_val=100)
        self.assertTrue(ok)
        self.assertEqual(val, 42)
        self.assertEqual(msg, "")

    def test_validar_inteiro_fora_do_limite(self):
        ok, val, msg = validar_inteiro("150", "Teste", min_val=0, max_val=100)
        self.assertFalse(ok)
        self.assertIn("menor ou igual a 100", msg)

    def test_validar_inteiro_texto_invalido(self):
        ok, val, msg = validar_inteiro("abc", "Teste")
        self.assertFalse(ok)
        self.assertIn("número inteiro válido", msg)

    def test_validar_float_virgula(self):
        ok, val, msg = validar_float("12,5", "Teste", min_val=0.0, max_val=20.0)
        self.assertTrue(ok)
        self.assertEqual(val, 12.5)


class TestValidacoesFormularios(unittest.TestCase):
    """Testes unitários para formulários complexos."""

    def test_validar_parametros_geracao_sucesso(self):
        ok, res, msg = validar_parametros_geracao("500", "42")
        self.assertTrue(ok)
        self.assertEqual(res["quantidade"], 500)
        self.assertEqual(res["semente"], 42)

    def test_validar_formulario_cliente_sucesso(self):
        cliente_valido = {
            "idade": "35",
            "renda_codigo": "3",
            "tempo_emprego": "5,5",
            "possui_imovel": "1",
            "possui_veiculo": "1",
            "credito_score": "3",
            "quantidade_filhos": "2",
            "possui_seguro": "1",
            "quantidade_seguros_ativos": "1",
        }
        ok, res, msg = validar_formulario_cliente(cliente_valido)
        self.assertTrue(ok)
        self.assertEqual(res["idade"], 35.0)
        self.assertEqual(res["tempo_emprego"], 5.5)

    def test_validar_formulario_cliente_campo_faltante(self):
        cliente_incompleto = {
            "idade": "35",
            "renda_codigo": "3",
            # faltam outros campos
        }
        ok, res, msg = validar_formulario_cliente(cliente_incompleto)
        self.assertFalse(ok)
        self.assertIn("obrigatório", msg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
