# -*- coding: utf-8 -*-
"""
test_exportacoes.py — Testes Automatizados de Exportação e Persistência
========================================================================
Valida o módulo exportacoes.py com foco em:
    - Exportação de CSV, JSON e TXT
    - Salvamento de gráficos em PNG
    - Persistência manual do modelo em JSON (sem joblib)
    - Reconstrução e integridade de modelos restaurados
    - Tratamento de arquivos ausentes, corrompidos ou incompatíveis

Execução:
    python tests/test_exportacoes.py
"""

import os
import sys
import json
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gerador_base import GeradorBaseSintetica
from predicao import PreparadorDados
from modelo import RegressaoLinearMultiplaManual
from exportacoes import GerenciadorExportacoes
from visualizacoes import gerar_grafico_distribuicao


class TestExportacoes(unittest.TestCase):
    """Testes para o gerenciador de exportações e persistência de modelos."""

    def setUp(self):
        self.diretorio_temp = tempfile.mkdtemp()
        self.df_base = GeradorBaseSintetica(semente=42).gerar(100)
        self.preparador = PreparadorDados(semente=42)
        self.dados_prep = self.preparador.preparar(self.df_base, alvo="propensao_contratacao")

        self.modelo = RegressaoLinearMultiplaManual("propensao_contratacao")
        self.modelo.treinar(
            self.dados_prep["X_treino"],
            self.dados_prep["y_treino"],
            nomes_features=self.dados_prep["colunas_preditoras"]
        )

    def tearDown(self):
        shutil.rmtree(self.diretorio_temp, ignore_errors=True)

    def test_exportar_csv(self):
        """Verifica se o CSV é gerado corretamente."""
        caminho_csv = os.path.join(self.diretorio_temp, "base.csv")
        dest = GerenciadorExportacoes.exportar_csv_base(self.df_base, caminho=caminho_csv)
        self.assertTrue(os.path.exists(dest))
        df_lido = pd.read_csv(dest)
        self.assertEqual(len(df_lido), 100)

    def test_exportar_estatisticas_json(self):
        """Verifica exportação de estatísticas em JSON."""
        caminho_json = os.path.join(self.diretorio_temp, "stats.json")
        data = {"media_idade": 45.2, "total": 100}
        dest = GerenciadorExportacoes.exportar_estatisticas_json(data, caminho=caminho_json)
        self.assertTrue(os.path.exists(dest))
        with open(dest, "r", encoding="utf-8") as f:
            lido = json.load(f)
        self.assertEqual(lido["media_idade"], 45.2)

    def test_exportar_relatorio_texto(self):
        """Verifica geração de arquivo TXT."""
        caminho_txt = os.path.join(self.diretorio_temp, "relatorio.txt")
        texto = "Relatorio de teste do modelo"
        dest = GerenciadorExportacoes.exportar_relatorio_texto(texto, caminho=caminho_txt)
        self.assertTrue(os.path.exists(dest))
        with open(dest, "r", encoding="utf-8") as f:
            conteudo = f.read()
        self.assertEqual(conteudo, texto)

    def test_salvar_e_carregar_modelo_json_sucesso(self):
        """Verifica salvar e restaurar um modelo JSON com coeficientes e parâmetros de treino."""
        caminho_json = os.path.join(self.diretorio_temp, "modelo_teste.json")
        params_norm = self.dados_prep["params_normalizacao"]

        dest = GerenciadorExportacoes.salvar_modelo_parametros_json(
            self.modelo, params_norm, caminho=caminho_json
        )
        self.assertTrue(os.path.exists(dest))

        ok, modelo_restaurado, params_restaurados, msg = GerenciadorExportacoes.carregar_modelo_parametros_json(dest)
        self.assertTrue(ok)
        self.assertEqual(msg, "")
        self.assertEqual(modelo_restaurado._alvo, "propensao_contratacao")
        self.assertAlmostEqual(modelo_restaurado.intercepto, self.modelo.intercepto, places=6)
        np.testing.assert_array_almost_equal(modelo_restaurado.coeficientes, self.modelo.coeficientes, decimal=6)

    def test_carregar_modelo_arquivo_inexistente(self):
        """Verifica erro amigável para arquivo não encontrado."""
        caminho = os.path.join(self.diretorio_temp, "inexistente.json")
        ok, mod, params, msg = GerenciadorExportacoes.carregar_modelo_parametros_json(caminho)
        self.assertFalse(ok)
        self.assertIn("Arquivo não encontrado", msg)

    def test_carregar_modelo_arquivo_corrompido(self):
        """Verifica tratamento de JSON corrompido ou malformado."""
        caminho = os.path.join(self.diretorio_temp, "corrompido.json")
        with open(caminho, "w", encoding="utf-8") as f:
            f.write("{ json invalido: 123 ")

        ok, mod, params, msg = GerenciadorExportacoes.carregar_modelo_parametros_json(caminho)
        self.assertFalse(ok)
        self.assertIn("não é um JSON válido", msg)

    def test_carregar_modelo_schema_incompativel(self):
        """Verifica tratamento de JSON válido mas sem chaves obrigatórias de modelo."""
        caminho = os.path.join(self.diretorio_temp, "incompativel.json")
        with open(caminho, "w", encoding="utf-8") as f:
            json.dump({"alguma_chave": 123}, f)

        ok, mod, params, msg = GerenciadorExportacoes.carregar_modelo_parametros_json(caminho)
        self.assertFalse(ok)
        self.assertIn("chave", msg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
