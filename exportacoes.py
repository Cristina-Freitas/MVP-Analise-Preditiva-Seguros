# -*- coding: utf-8 -*-
"""
exportacoes.py — Exportações e Persistência de Dados e Modelos
==============================================================
Módulo responsável pela exportação de dados, relatórios, gráficos e pela
persistência de parâmetros de modelos sem o uso de bibliotecas terceiras
de Machine Learning (sem joblib ou pickle de estimadores).

Responsabilidade única: gerenciar operações de entrada/saída de arquivos (I/O)
para relatórios em TXT, exportação de CSV, parâmetros em JSON e salvamento de imagens.

Regras de Persistência do Modelo:
    - Salva todos os parâmetros necessários para reconstruir a previsão:
      versão_estrutura, data_treinamento, colunas_preditoras, variavel_alvo,
      medias_treino, desvios_treino, intercepto (β₀) e coeficientes (βᵢ).
    - Valida integridade e compatibilidade de arquivos corrompidos ou com schema incorreto.
"""

import os
import json
import datetime
from typing import Dict, Any, Tuple, Optional
import pandas as pd
import numpy as np
from matplotlib.figure import Figure

from config import Caminhos, ConfiguracaoSistema
from modelo import RegressaoLinearMultiplaManual
from predicao import PreparadorDados, GeradorPrevisao


class GerenciadorExportacoes:
    """
    Gerencia a exportação de artefatos e a persistência em disco do sistema.
    """

    VERSAO_SCHEMA_MODELO = "1.0.0"

    @staticmethod
    def garantir_diretorios() -> None:
        """Garante que as pastas de exportação existam."""
        os.makedirs(Caminhos.DADOS, exist_ok=True)
        os.makedirs(Caminhos.EXPORTACOES, exist_ok=True)
        os.makedirs(Caminhos.RELATORIOS, exist_ok=True)
        os.makedirs(Caminhos.GRAFICOS, exist_ok=True)
        os.makedirs(Caminhos.LOGS, exist_ok=True)

    # ----------------------------------------------------------
    # 1. Exportação de Base Sintética (CSV)
    # ----------------------------------------------------------

    @classmethod
    def exportar_csv_base(cls, df: pd.DataFrame, caminho: Optional[str] = None) -> str:
        """Exporta o DataFrame da base sintética em formato CSV."""
        cls.garantir_diretorios()
        dest = caminho or str(Caminhos.CSV_DADOS)
        df.to_csv(dest, index=False, encoding="utf-8")
        return dest

    # ----------------------------------------------------------
    # 2. Exportação de Relatórios e Métricas (JSON / TXT)
    # ----------------------------------------------------------

    @classmethod
    def exportar_estatisticas_json(cls, estatisticas_dict: Dict[str, Any], caminho: Optional[str] = None) -> str:
        """Exporta as estatísticas descritivas em formato JSON."""
        cls.garantir_diretorios()
        dest = caminho or str(Caminhos.RELATORIOS / "estatisticas_descritivas.json")
        with open(dest, "w", encoding="utf-8") as f:
            json.dump(estatisticas_dict, f, indent=4, ensure_ascii=False)
        return dest

    @classmethod
    def exportar_relatorio_texto(cls, texto_relatorio: str, caminho: Optional[str] = None) -> str:
        """Exporta um relatório textual consolidado."""
        cls.garantir_diretorios()
        dest = caminho or str(Caminhos.RELATORIOS / "relatorio_analise_preditiva.txt")
        with open(dest, "w", encoding="utf-8") as f:
            f.write(texto_relatorio)
        return dest

    @classmethod
    def exportar_analise_cliente_json(cls, analise_cliente_dict: Dict[str, Any], caminho: Optional[str] = None) -> str:
        """Exporta a simulação de análise preditiva individual do cliente em JSON."""
        cls.garantir_diretorios()
        dest = caminho or str(Caminhos.RELATORIOS / "analise_cliente_individual.json")
        with open(dest, "w", encoding="utf-8") as f:
            json.dump(analise_cliente_dict, f, indent=4, ensure_ascii=False)
        return dest

    # ----------------------------------------------------------
    # 3. Exportação de Gráficos (PNG)
    # ----------------------------------------------------------

    @classmethod
    def exportar_grafico_png(cls, fig: Figure, nome_arquivo: str) -> str:
        """Salva uma figura Matplotlib em formato PNG."""
        cls.garantir_diretorios()
        if not nome_arquivo.endswith(".png"):
            nome_arquivo += ".png"
        dest = str(Caminhos.GRAFICOS / nome_arquivo)
        fig.savefig(dest, dpi=150, bbox_inches="tight")
        return dest

    # ----------------------------------------------------------
    # 4. Persistência Manual do Modelo e Normalização (JSON)
    # ----------------------------------------------------------

    @classmethod
    def salvar_modelo_parametros_json(
        cls,
        modelo: RegressaoLinearMultiplaManual,
        params_normalizacao: Dict[str, Any],
        caminho: Optional[str] = None
    ) -> str:
        """
        Salva todos os parâmetros necessários para reconstruir a previsão sem retreinamento:
        - versão do schema
        - data de treinamento
        - variável-alvo
        - colunas preditoras
        - médias e desvios de normalização (do treino)
        - intercepto (β₀) e coeficientes (βᵢ)
        """
        cls.garantir_diretorios()
        alvo = modelo._alvo
        dest = caminho or str(Caminhos.RELATORIOS / f"modelo_parametros_{alvo}.json")

        dados_modelo = {
            "versao_estrutura": cls.VERSAO_SCHEMA_MODELO,
            "data_treinamento": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "variavel_alvo": alvo,
            "colunas_preditoras": params_normalizacao["colunas"],
            "normalizacao": {
                "medias": [float(m) for m in params_normalizacao["medias"]],
                "desvios": [float(d) for d in params_normalizacao["desvios"]],
            },
            "modelo": {
                "intercepto": float(modelo.intercepto),
                "coeficientes": [float(c) for c in modelo.coeficientes],
                "n_features": int(modelo._n_features),
                "n_treino": int(modelo._n_treino),
            }
        }

        with open(dest, "w", encoding="utf-8") as f:
            json.dump(dados_modelo, f, indent=4, ensure_ascii=False)

        return dest

    @classmethod
    def carregar_modelo_parametros_json(
        cls,
        caminho: str
    ) -> Tuple[bool, Optional[RegressaoLinearMultiplaManual], Optional[Dict[str, Any]], str]:
        """
        Carrega e valida um modelo previamente salvo em JSON.

        Retorno:
            Tuple[bool, modelo, params_normalizacao, mensagem_erro]
        """
        if not os.path.exists(caminho):
            return False, None, None, f"Arquivo não encontrado: '{caminho}'"

        try:
            with open(caminho, "r", encoding="utf-8") as f:
                dados = json.load(f)

            # Validação do Schema
            chaves_obrigatorias = ["versao_estrutura", "variavel_alvo", "colunas_preditoras", "normalizacao", "modelo"]
            for ch in chaves_obrigatorias:
                if ch not in dados:
                    return False, None, None, f"Arquivo corrompido ou incompatível: chave '{ch}' ausente."

            norm = dados["normalizacao"]
            mod = dados["modelo"]

            if "medias" not in norm or "desvios" not in norm:
                return False, None, None, "Seção 'normalizacao' corrompida."

            if "intercepto" not in mod or "coeficientes" not in mod:
                return False, None, None, "Seção 'modelo' corrompida."

            # Reconstrução do Modelo
            modelo = RegressaoLinearMultiplaManual(nome_alvo=dados["variavel_alvo"])
            beta = [mod["intercepto"]] + list(mod["coeficientes"])
            modelo._coeficientes = np.array(beta, dtype=float)
            modelo._treinado = True
            modelo._n_features = mod["n_features"]
            modelo._n_treino = mod.get("n_treino", 0)
            modelo._nomes_features = dados["colunas_preditoras"]

            params_norm = {
                "colunas": dados["colunas_preditoras"],
                "medias": np.array(norm["medias"], dtype=float),
                "desvios": np.array(norm["desvios"], dtype=float),
            }

            return True, modelo, params_norm, ""

        except json.JSONDecodeError:
            return False, None, None, "O arquivo selecionado não é um JSON válido ou está corrompido."
        except Exception as e:
            return False, None, None, f"Falha ao carregar modelo: {e}"
