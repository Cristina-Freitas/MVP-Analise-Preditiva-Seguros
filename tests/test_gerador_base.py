# -*- coding: utf-8 -*-
"""
test_gerador_base.py — Testes do Gerador de Base Sintética
===========================================================
Suíte de testes para validar a classe GeradorBaseSintetica.

Testes cobertos:
    - Reprodutibilidade (mesma semente = mesmos dados)
    - Quantidade correta de registros
    - Presença de todas as colunas esperadas
    - Ausência de valores nulos
    - Faixas válidas de todos os campos
    - Relações probabilísticas do domínio de seguros
    - Consistência entre campos relacionados
    - Exportação e releitura do CSV

Execução:
    python -m pytest tests/test_gerador_base.py -v
    ou
    python tests/test_gerador_base.py
"""

import os
import sys
import tempfile
import unittest

# Adiciona o diretório raiz ao sys.path para importar os módulos do projeto
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from gerador_base import (
    GeradorBaseSintetica,
    MAPA_FAIXA_RENDA,
    MAPA_CREDITO_SCORE,
    INFLUENCIA_VINCULO,
)


# ============================================================
# Constantes dos testes
# ============================================================

SEMENTE_PADRAO = 42
SEMENTE_ALTERNATIVA = 99
QUANTIDADE_PADRAO = 100
QUANTIDADE_ESTATISTICA = 200   # Mais registros para testes probabilísticos
QUANTIDADE_MINIMA = 10

COLUNAS_ESPERADAS = [
    "id_cliente",
    "idade",
    "faixa_etaria",
    "faixa_renda",
    "renda_codigo",
    "vinculo_profissional",
    "tempo_emprego",
    "possui_imovel",
    "possui_veiculo",
    "historico_credito",
    "credito_score",
    "estado_civil",
    "quantidade_filhos",
    "faixa_etaria_filhos",
    "possui_seguro",
    "quantidade_seguros_ativos",
    "propensao_contratacao",
    "permanencia_estimada",
    "risco_churn",
]

VINCULOS_VALIDOS = set(INFLUENCIA_VINCULO.keys())
HISTORICOS_VALIDOS = set(MAPA_CREDITO_SCORE.keys())
ESTADOS_CIVIS_VALIDOS = {
    "Solteiro", "Casado", "Divorciado", "Viúvo", "União Estável"
}
FAIXAS_ETARIAS_VALIDAS = {
    "18-25", "26-35", "36-45", "46-55", "56-65", "66 ou mais"
}
FAIXAS_ETARIAS_FILHOS_VALIDAS = {
    "Não aplicável", "0-5 anos", "6-12 anos",
    "13-17 anos", "18+ anos", "Misto"
}
FAIXAS_RENDA_VALIDAS = set(MAPA_FAIXA_RENDA.values())


# ============================================================
# Classe 1 — Reprodutibilidade
# ============================================================

class TestReproducibilidade(unittest.TestCase):
    """Testa que a mesma semente sempre produz os mesmos dados."""

    def test_mesma_semente_gera_dataframes_identicos(self):
        """
        A mesma semente deve produzir exatamente o mesmo DataFrame.
        Isso é fundamental para reprodutibilidade dos experimentos.
        """
        g1 = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        df1 = g1.gerar(QUANTIDADE_PADRAO)

        g2 = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        df2 = g2.gerar(QUANTIDADE_PADRAO)

        self.assertTrue(
            df1.equals(df2),
            "DataFrames com a mesma semente devem ser idênticos."
        )

    def test_sementes_diferentes_geram_dados_distintos(self):
        """
        Sementes diferentes devem produzir dados estatisticamente distintos.
        """
        g1 = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        df1 = g1.gerar(QUANTIDADE_PADRAO)

        g2 = GeradorBaseSintetica(semente=SEMENTE_ALTERNATIVA)
        df2 = g2.gerar(QUANTIDADE_PADRAO)

        # Ao menos as propensões médias devem diferir
        self.assertFalse(
            df1.equals(df2),
            "DataFrames com sementes diferentes devem ser distintos."
        )

    def test_segunda_chamada_ao_gerar_e_reprodutivel(self):
        """
        Chamar gerar() duas vezes no mesmo objeto deve produzir
        o mesmo resultado (RNG reiniciado a cada chamada).
        """
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        df1 = g.gerar(QUANTIDADE_PADRAO)
        df2 = g.gerar(QUANTIDADE_PADRAO)

        self.assertTrue(
            df1.equals(df2),
            "Chamar gerar() duas vezes deve produzir o mesmo resultado."
        )


# ============================================================
# Classe 2 — Quantidade e IDs
# ============================================================

class TestQuantidadeEIds(unittest.TestCase):
    """Testa a quantidade de registros e a sequência de IDs."""

    def test_gera_100_registros(self):
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        df = g.gerar(100)
        self.assertEqual(len(df), 100, "Devem ser gerados exatamente 100 registros.")

    def test_gera_50_registros(self):
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        df = g.gerar(50)
        self.assertEqual(len(df), 50)

    def test_gera_200_registros(self):
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        df = g.gerar(200)
        self.assertEqual(len(df), 200)

    def test_ids_sao_sequenciais_a_partir_de_1(self):
        """IDs devem ser inteiros de 1 até quantidade (sem lacunas)."""
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        df = g.gerar(QUANTIDADE_PADRAO)
        ids_esperados = list(range(1, QUANTIDADE_PADRAO + 1))
        self.assertEqual(
            list(df["id_cliente"]), ids_esperados,
            "IDs devem ser sequenciais de 1 a 100."
        )

    def test_ids_sao_unicos(self):
        """Não deve haver IDs duplicados."""
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        df = g.gerar(QUANTIDADE_PADRAO)
        self.assertEqual(
            df["id_cliente"].nunique(), QUANTIDADE_PADRAO,
            "Todos os IDs devem ser únicos."
        )

    def test_quantidade_minima_levanta_excecao_se_menor_que_10(self):
        """Quantidade < 10 deve lançar ValueError."""
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        with self.assertRaises(ValueError):
            g.gerar(5)

    def test_quantidade_zero_levanta_excecao(self):
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        with self.assertRaises(ValueError):
            g.gerar(0)


# ============================================================
# Classe 3 — Estrutura do DataFrame
# ============================================================

class TestEstrutura(unittest.TestCase):
    """Testa a presença e o tipo das colunas."""

    @classmethod
    def setUpClass(cls):
        """Gera a base uma única vez para todos os testes desta classe."""
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        cls.df = g.gerar(QUANTIDADE_PADRAO)

    def test_todas_as_colunas_esperadas_presentes(self):
        """Todas as 19 colunas especificadas devem estar presentes."""
        for coluna in COLUNAS_ESPERADAS:
            self.assertIn(
                coluna, self.df.columns,
                f"Coluna obrigatória ausente: '{coluna}'"
            )

    def test_sem_valores_nulos_em_nenhuma_coluna(self):
        """Nenhuma célula do DataFrame deve ser nula (NaN)."""
        total_nulos = self.df.isnull().sum().sum()
        self.assertEqual(
            total_nulos, 0,
            f"Foram encontrados {total_nulos} valores nulos na base gerada."
        )

    def test_numero_de_colunas(self):
        """O DataFrame deve ter exatamente 19 colunas."""
        self.assertEqual(
            len(self.df.columns), len(COLUNAS_ESPERADAS),
            f"Esperado {len(COLUNAS_ESPERADAS)} colunas, "
            f"encontrado {len(self.df.columns)}."
        )


# ============================================================
# Classe 4 — Faixas e Valores Válidos
# ============================================================

class TestFaixasValidas(unittest.TestCase):
    """Testa se todos os campos estão dentro das faixas esperadas."""

    @classmethod
    def setUpClass(cls):
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        cls.df = g.gerar(QUANTIDADE_ESTATISTICA)

    def test_idade_entre_18_e_75(self):
        self.assertTrue((self.df["idade"] >= 18).all(), "Idade mínima deve ser 18.")
        self.assertTrue((self.df["idade"] <= 75).all(), "Idade máxima deve ser 75.")

    def test_renda_codigo_entre_1_e_5(self):
        self.assertTrue((self.df["renda_codigo"] >= 1).all())
        self.assertTrue((self.df["renda_codigo"] <= 5).all())

    def test_faixa_renda_pertence_ao_conjunto_valido(self):
        invalidas = set(self.df["faixa_renda"]) - FAIXAS_RENDA_VALIDAS
        self.assertEqual(len(invalidas), 0, f"Faixas de renda inválidas: {invalidas}")

    def test_faixa_etaria_pertence_ao_conjunto_valido(self):
        invalidas = set(self.df["faixa_etaria"]) - FAIXAS_ETARIAS_VALIDAS
        self.assertEqual(len(invalidas), 0, f"Faixas etárias inválidas: {invalidas}")

    def test_vinculo_profissional_pertence_ao_conjunto_valido(self):
        invalidos = set(self.df["vinculo_profissional"]) - VINCULOS_VALIDOS
        self.assertEqual(len(invalidos), 0, f"Vínculos inválidos: {invalidos}")

    def test_historico_credito_pertence_ao_conjunto_valido(self):
        invalidos = set(self.df["historico_credito"]) - HISTORICOS_VALIDOS
        self.assertEqual(len(invalidos), 0, f"Históricos inválidos: {invalidos}")

    def test_credito_score_entre_1_e_4(self):
        self.assertTrue((self.df["credito_score"] >= 1).all())
        self.assertTrue((self.df["credito_score"] <= 4).all())

    def test_estado_civil_pertence_ao_conjunto_valido(self):
        invalidos = set(self.df["estado_civil"]) - ESTADOS_CIVIS_VALIDOS
        self.assertEqual(len(invalidos), 0, f"Estados civis inválidos: {invalidos}")

    def test_faixa_etaria_filhos_pertence_ao_conjunto_valido(self):
        invalidas = set(self.df["faixa_etaria_filhos"]) - FAIXAS_ETARIAS_FILHOS_VALIDAS
        self.assertEqual(len(invalidas), 0, f"Faixas etárias filhos inválidas: {invalidas}")

    def test_propensao_entre_5_e_95(self):
        self.assertTrue((self.df["propensao_contratacao"] >= 5).all())
        self.assertTrue((self.df["propensao_contratacao"] <= 95).all())

    def test_churn_entre_5_e_95(self):
        self.assertTrue((self.df["risco_churn"] >= 5).all())
        self.assertTrue((self.df["risco_churn"] <= 95).all())

    def test_permanencia_entre_3_e_120(self):
        self.assertTrue(
            (self.df["permanencia_estimada"] >= 3).all(),
            "Permanência mínima deve ser 3 meses."
        )
        self.assertTrue(
            (self.df["permanencia_estimada"] <= 120).all(),
            "Permanência máxima deve ser 120 meses."
        )

    def test_filhos_nao_negativo(self):
        self.assertTrue((self.df["quantidade_filhos"] >= 0).all())

    def test_seguros_nao_negativo(self):
        self.assertTrue((self.df["quantidade_seguros_ativos"] >= 0).all())

    def test_seguros_nao_excedem_5(self):
        self.assertTrue((self.df["quantidade_seguros_ativos"] <= 5).all())

    def test_tempo_emprego_nao_negativo(self):
        self.assertTrue((self.df["tempo_emprego"] >= 0).all())

    def test_campos_binarios_sao_0_ou_1(self):
        for campo in ("possui_imovel", "possui_veiculo", "possui_seguro"):
            invalidos = ~self.df[campo].isin([0, 1])
            self.assertFalse(
                invalidos.any(),
                f"Campo '{campo}' deve conter apenas 0 ou 1."
            )


# ============================================================
# Classe 5 — Consistência entre campos relacionados
# ============================================================

class TestConsistencia(unittest.TestCase):
    """Testa a coerência entre campos que devem ter relação lógica."""

    @classmethod
    def setUpClass(cls):
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        cls.df = g.gerar(QUANTIDADE_ESTATISTICA)

    def test_sem_seguro_implica_zero_seguros_ativos(self):
        """
        Clientes sem seguro (possui_seguro=0) devem ter
        obrigatoriamente 0 seguros ativos.
        """
        sem_seguro = self.df[self.df["possui_seguro"] == 0]
        seguros_ativos = sem_seguro["quantidade_seguros_ativos"]
        self.assertTrue(
            (seguros_ativos == 0).all(),
            "Clientes sem seguro devem ter 0 seguros ativos."
        )

    def test_com_seguro_tem_ao_menos_um_seguro_ativo(self):
        """
        Clientes com seguro (possui_seguro=1) devem ter
        ao menos 1 seguro ativo.
        """
        com_seguro = self.df[self.df["possui_seguro"] == 1]
        self.assertTrue(
            (com_seguro["quantidade_seguros_ativos"] >= 1).all(),
            "Clientes com seguro devem ter pelo menos 1 seguro ativo."
        )

    def test_sem_filhos_faixa_etaria_filhos_nao_aplicavel(self):
        """
        Clientes sem filhos devem ter faixa_etaria_filhos = 'Não aplicável'.
        """
        sem_filhos = self.df[self.df["quantidade_filhos"] == 0]
        resultado = sem_filhos["faixa_etaria_filhos"]
        self.assertTrue(
            (resultado == "Não aplicável").all(),
            "Clientes sem filhos devem ter faixa_etaria_filhos = 'Não aplicável'."
        )

    def test_com_filhos_faixa_etaria_filhos_nao_e_nao_aplicavel(self):
        """
        Clientes com filhos não devem ter faixa_etaria_filhos = 'Não aplicável'.
        """
        com_filhos = self.df[self.df["quantidade_filhos"] > 0]
        resultado = com_filhos["faixa_etaria_filhos"]
        self.assertFalse(
            (resultado == "Não aplicável").any(),
            "Clientes com filhos não devem ter faixa_etaria_filhos = 'Não aplicável'."
        )

    def test_faixa_etaria_coerente_com_idade(self):
        """
        A faixa etária deve corresponder corretamente à idade do cliente.
        """
        for _, linha in self.df.iterrows():
            idade = linha["idade"]
            faixa = linha["faixa_etaria"]
            if 18 <= idade <= 25:
                esperada = "18-25"
            elif 26 <= idade <= 35:
                esperada = "26-35"
            elif 36 <= idade <= 45:
                esperada = "36-45"
            elif 46 <= idade <= 55:
                esperada = "46-55"
            elif 56 <= idade <= 65:
                esperada = "56-65"
            else:
                esperada = "66 ou mais"

            self.assertEqual(
                faixa, esperada,
                f"Idade {idade} deve ter faixa '{esperada}', mas tem '{faixa}'."
            )

    def test_credito_score_coerente_com_historico_credito(self):
        """
        O credito_score deve corresponder ao histórico de crédito textual.
        """
        mapa_inv = {v: k for k, v in MAPA_CREDITO_SCORE.items()}
        for _, linha in self.df.iterrows():
            score = linha["credito_score"]
            historico = linha["historico_credito"]
            esperado = mapa_inv.get(score)
            self.assertEqual(
                historico, esperado,
                f"credito_score={score} deveria corresponder a '{esperado}', "
                f"mas tem '{historico}'."
            )

    def test_faixa_renda_coerente_com_renda_codigo(self):
        """
        A faixa_renda textual deve corresponder ao renda_codigo numérico.
        """
        for _, linha in self.df.iterrows():
            codigo = linha["renda_codigo"]
            faixa = linha["faixa_renda"]
            esperada = MAPA_FAIXA_RENDA.get(codigo)
            self.assertEqual(
                faixa, esperada,
                f"renda_codigo={codigo} deveria corresponder a '{esperada}', "
                f"mas tem '{faixa}'."
            )

    def test_desempregado_e_aposentado_tem_tempo_emprego_zero(self):
        """
        Desempregados, aposentados e estudantes não têm emprego atual.
        """
        sem_emprego = self.df[
            self.df["vinculo_profissional"].isin(
                ["Desempregado", "Aposentado", "Estudante"]
            )
        ]
        self.assertTrue(
            (sem_emprego["tempo_emprego"] == 0).all(),
            "Desempregados, aposentados e estudantes devem ter tempo_emprego=0."
        )

    def test_tempo_emprego_nao_excede_anos_disponiveis(self):
        """
        O tempo no emprego não pode exceder (idade - 18) anos,
        pois 18 é a idade mínima de trabalho.
        """
        com_emprego = self.df[self.df["tempo_emprego"] > 0]
        anos_max = com_emprego["idade"] - 18
        self.assertTrue(
            (com_emprego["tempo_emprego"] <= anos_max).all(),
            "O tempo no emprego não pode exceder (idade - 18) anos."
        )


# ============================================================
# Classe 6 — Relações Probabilísticas do Domínio
# ============================================================

class TestRelacoesProbabilisticas(unittest.TestCase):
    """
    Testa as relações probabilísticas do domínio de seguros.

    Atenção: Estes testes verificam TENDÊNCIAS ESTATÍSTICAS,
    não certezas absolutas. Por isso usamos uma base maior (200 clientes)
    para reduzir a variabilidade amostral.
    """

    @classmethod
    def setUpClass(cls):
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        cls.df = g.gerar(QUANTIDADE_ESTATISTICA)

    def test_renda_alta_maior_taxa_de_imovel(self):
        """
        Clientes com renda alta (4-5) devem possuir imóvel
        em proporção MAIOR que clientes com renda baixa (1-2).
        Fonte: regra de negócio — renda influencia posse de bens.
        """
        renda_alta = self.df[self.df["renda_codigo"] >= 4]["possui_imovel"].mean()
        renda_baixa = self.df[self.df["renda_codigo"] <= 2]["possui_imovel"].mean()
        self.assertGreater(
            renda_alta, renda_baixa,
            f"Renda alta: {renda_alta:.2f} deve ser > Renda baixa: {renda_baixa:.2f}"
        )

    def test_renda_alta_maior_taxa_de_veiculo(self):
        """
        Clientes com renda alta devem possuir veículo em maior proporção.
        """
        renda_alta = self.df[self.df["renda_codigo"] >= 4]["possui_veiculo"].mean()
        renda_baixa = self.df[self.df["renda_codigo"] <= 2]["possui_veiculo"].mean()
        self.assertGreater(renda_alta, renda_baixa)

    def test_credito_bom_maior_propensao_contratacao(self):
        """
        Clientes com crédito Bom/Excelente devem ter propensão
        média maior que clientes com crédito Regular/Ruim.
        """
        credito_bom = self.df[
            self.df["credito_score"] >= 3
        ]["propensao_contratacao"].mean()
        credito_ruim = self.df[
            self.df["credito_score"] <= 2
        ]["propensao_contratacao"].mean()
        self.assertGreater(
            credito_bom, credito_ruim,
            f"Crédito bom: {credito_bom:.2f} deve ser > Crédito ruim: {credito_ruim:.2f}"
        )

    def test_mais_seguros_menor_churn(self):
        """
        Clientes com mais seguros ativos devem ter risco de churn MENOR.
        Fonte: mais seguros = maior vínculo com a seguradora.
        """
        mais_seguros = self.df[
            self.df["quantidade_seguros_ativos"] >= 2
        ]["risco_churn"].mean()
        menos_seguros = self.df[
            self.df["quantidade_seguros_ativos"] <= 1
        ]["risco_churn"].mean()
        self.assertLess(
            mais_seguros, menos_seguros,
            f"Mais seguros: {mais_seguros:.2f} deve ser < Menos seguros: {menos_seguros:.2f}"
        )

    def test_mais_seguros_maior_permanencia(self):
        """
        Clientes com mais seguros ativos devem ter permanência estimada MAIOR.
        """
        mais_seguros = self.df[
            self.df["quantidade_seguros_ativos"] >= 2
        ]["permanencia_estimada"].mean()
        menos_seguros = self.df[
            self.df["quantidade_seguros_ativos"] <= 1
        ]["permanencia_estimada"].mean()
        self.assertGreater(
            mais_seguros, menos_seguros,
            f"Mais seguros: {mais_seguros:.2f} deve ser > Menos seguros: {menos_seguros:.2f}"
        )

    def test_credito_bom_menor_churn(self):
        """
        Clientes com crédito Bom/Excelente devem ter risco de churn MENOR.
        """
        credito_bom = self.df[
            self.df["credito_score"] >= 3
        ]["risco_churn"].mean()
        credito_ruim = self.df[
            self.df["credito_score"] <= 2
        ]["risco_churn"].mean()
        self.assertLess(
            credito_bom, credito_ruim,
            f"Crédito bom: {credito_bom:.2f} deve ser < Crédito ruim: {credito_ruim:.2f}"
        )

    def test_renda_alta_menor_churn(self):
        """
        Clientes com renda alta devem ter risco de churn MENOR.
        """
        renda_alta = self.df[
            self.df["renda_codigo"] >= 4
        ]["risco_churn"].mean()
        renda_baixa = self.df[
            self.df["renda_codigo"] <= 2
        ]["risco_churn"].mean()
        self.assertLess(renda_alta, renda_baixa)

    def test_ha_diversidade_nos_alvos_propensao(self):
        """
        A propensão não deve ser constante — deve haver variação real.
        Desvio-padrão mínimo de 5 pontos.
        """
        desvio = self.df["propensao_contratacao"].std()
        self.assertGreater(
            desvio, 5.0,
            f"Propensão deve ter variação real. Desvio-padrão: {desvio:.2f}"
        )

    def test_ha_diversidade_nos_vinculos(self):
        """
        Deve haver pelo menos 4 tipos distintos de vínculo profissional.
        """
        tipos = self.df["vinculo_profissional"].nunique()
        self.assertGreaterEqual(
            tipos, 4,
            f"Esperado pelo menos 4 tipos de vínculo, encontrado: {tipos}"
        )

    def test_ha_diversidade_nos_estados_civis(self):
        """
        Deve haver pelo menos 3 estados civis distintos.
        """
        tipos = self.df["estado_civil"].nunique()
        self.assertGreaterEqual(
            tipos, 3,
            f"Esperado pelo menos 3 estados civis, encontrado: {tipos}"
        )


# ============================================================
# Classe 7 — Exportação CSV
# ============================================================

class TestExportacaoCSV(unittest.TestCase):
    """Testa a exportação da base para arquivo CSV."""

    def test_exportar_cria_arquivo(self):
        """O método exportar_csv deve criar o arquivo no caminho informado."""
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        g.gerar(QUANTIDADE_PADRAO)

        with tempfile.TemporaryDirectory() as tmpdir:
            caminho = os.path.join(tmpdir, "teste.csv")
            g.exportar_csv(caminho)
            self.assertTrue(
                os.path.isfile(caminho),
                f"Arquivo CSV não encontrado em: {caminho}"
            )

    def test_csv_tem_quantidade_correta_de_linhas(self):
        """O CSV exportado deve ter o mesmo número de registros do DataFrame."""
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        g.gerar(QUANTIDADE_PADRAO)

        with tempfile.TemporaryDirectory() as tmpdir:
            caminho = os.path.join(tmpdir, "teste.csv")
            g.exportar_csv(caminho)
            df_lido = pd.read_csv(caminho, encoding="utf-8-sig")
            self.assertEqual(
                len(df_lido), QUANTIDADE_PADRAO,
                f"CSV deve ter {QUANTIDADE_PADRAO} linhas, mas tem {len(df_lido)}."
            )

    def test_csv_tem_todas_as_colunas(self):
        """O CSV exportado deve conter todas as colunas esperadas."""
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        g.gerar(QUANTIDADE_PADRAO)

        with tempfile.TemporaryDirectory() as tmpdir:
            caminho = os.path.join(tmpdir, "teste.csv")
            g.exportar_csv(caminho)
            df_lido = pd.read_csv(caminho, encoding="utf-8-sig")
            for coluna in COLUNAS_ESPERADAS:
                self.assertIn(
                    coluna, df_lido.columns,
                    f"Coluna '{coluna}' ausente no CSV exportado."
                )

    def test_exportar_sem_gerar_levanta_value_error(self):
        """Exportar sem gerar antes deve lançar ValueError."""
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        with self.assertRaises(ValueError):
            g.exportar_csv("/tmp/sem_gerar.csv")

    def test_exportar_cria_pasta_pai_se_nao_existir(self):
        """
        exportar_csv deve criar a pasta de destino automaticamente
        se ela não existir.
        """
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        g.gerar(QUANTIDADE_PADRAO)

        with tempfile.TemporaryDirectory() as tmpdir:
            # Subpasta que não existe ainda
            caminho = os.path.join(tmpdir, "nova_pasta", "teste.csv")
            g.exportar_csv(caminho)
            self.assertTrue(os.path.isfile(caminho))

    def test_csv_e_identico_ao_dataframe_original(self):
        """Os dados lidos do CSV devem ser idênticos ao DataFrame gerado."""
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        df_original = g.gerar(QUANTIDADE_PADRAO)

        with tempfile.TemporaryDirectory() as tmpdir:
            caminho = os.path.join(tmpdir, "teste.csv")
            g.exportar_csv(caminho)
            df_lido = pd.read_csv(caminho, encoding="utf-8-sig")

            # Verificar que as colunas numéricas são iguais
            colunas_numericas = [
                "id_cliente", "idade", "renda_codigo", "tempo_emprego",
                "possui_imovel", "possui_veiculo", "credito_score",
                "quantidade_filhos", "possui_seguro", "quantidade_seguros_ativos",
                "propensao_contratacao", "permanencia_estimada", "risco_churn"
            ]
            for coluna in colunas_numericas:
                pd.testing.assert_series_equal(
                    df_original[coluna].reset_index(drop=True),
                    df_lido[coluna].reset_index(drop=True),
                    check_names=True,
                    obj=f"Coluna '{coluna}' diverge entre DataFrame e CSV."
                )


# ============================================================
# Classe 8 — Métodos auxiliares do gerador
# ============================================================

class TestMetodosAuxiliares(unittest.TestCase):
    """Testa os métodos públicos auxiliares da classe."""

    def test_obter_dados_retorna_dataframe(self):
        """obter_dados() deve retornar o DataFrame gerado."""
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        g.gerar(QUANTIDADE_PADRAO)
        df = g.obter_dados()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), QUANTIDADE_PADRAO)

    def test_obter_dados_sem_gerar_levanta_excecao(self):
        """obter_dados() sem gerar antes deve lançar ValueError."""
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        with self.assertRaises(ValueError):
            g.obter_dados()

    def test_obter_resumo_retorna_dict_com_chaves_esperadas(self):
        """obter_resumo() deve retornar dicionário com as métricas básicas."""
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        g.gerar(QUANTIDADE_PADRAO)
        resumo = g.obter_resumo()

        chaves_esperadas = [
            "quantidade_clientes", "propensao_media", "permanencia_media",
            "churn_medio", "percentual_com_seguro", "percentual_com_imovel",
            "percentual_com_veiculo"
        ]
        for chave in chaves_esperadas:
            self.assertIn(chave, resumo, f"Chave ausente no resumo: '{chave}'")

    def test_obter_resumo_quantidade_correta(self):
        """obter_resumo() deve informar a quantidade correta de clientes."""
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        g.gerar(QUANTIDADE_PADRAO)
        resumo = g.obter_resumo()
        self.assertEqual(resumo["quantidade_clientes"], QUANTIDADE_PADRAO)

    def test_semente_e_preservada_apos_geracao(self):
        """O atributo semente não deve ser modificado após gerar()."""
        g = GeradorBaseSintetica(semente=SEMENTE_PADRAO)
        g.gerar(QUANTIDADE_PADRAO)
        self.assertEqual(g.semente, SEMENTE_PADRAO)


# ============================================================
# Ponto de entrada para execução direta
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
