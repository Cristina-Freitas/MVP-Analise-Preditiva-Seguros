# -*- coding: utf-8 -*-
"""
config.py — Configurações Centralizadas do Sistema
===================================================
Módulo responsável por centralizar todas as constantes, configurações
visuais, parâmetros do modelo, paleta de cores e caminhos de arquivo do sistema.

Responsabilidade única: ser a fonte de verdade para todas as
configurações da aplicação. Nenhum código hexadecimal de cor,
caminho de pasta ou parâmetro numérico deve ser definido fora deste módulo.
"""

import os
from pathlib import Path


class Cores:
    """Paleta de cores moderna (Dark Glassmorphism / Modern Tech)."""
    BG_DARK = "#1e1e2e"          # Fundo principal
    PANEL_BG = "#2b2b3d"         # Fundo dos painéis e cards
    ACCENT_PRIMARY = "#7f5af0"   # Roxo principal
    ACCENT_SECONDARY = "#2cb67d" # Verde para destaques positivos / botões de ação
    ACCENT_WARNING = "#ff8e3c"   # Laranja para avisos
    ACCENT_DANGER = "#e53170"    # Vermelho para alertas / deletar
    TEXT_MAIN = "#fffffe"        # Texto principal
    TEXT_MUTED = "#94a1b2"       # Texto secundário / rótulos
    BORDER = "#45475a"           # Bordas sutis
    TABLE_HEADER = "#313244"     # Cabeçalho de tabelas


class Fontes:
    """Fontes padrão utilizadas na interface gráfica."""
    TITULO_GRANDE = ("Segoe UI", 16, "bold")
    TITULO_ABA = ("Segoe UI", 14, "bold")
    SUBTITULO = ("Segoe UI", 11, "bold")
    CORPO = ("Segoe UI", 10, "normal")
    CORPO_BOLD = ("Segoe UI", 10, "bold")
    PEQUENA = ("Segoe UI", 9, "normal")
    MONOSPACED = ("Consolas", 10, "normal")


class ParametrosModelo:
    """Configurações e hiperparâmetros padrão do modelo e gerador."""
    SEMENTE_PADRAO = 42
    QTD_CLIENTES_PADRAO = 300
    PROPORCAO_TESTE_PADRAO = 0.20
    
    COLUNAS_PREDITORAS = [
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
    
    COLUNAS_ALVO = [
        "propensao_contratacao",
        "permanencia_estimada",
        "risco_churn",
    ]


class Caminhos:
    """Diretórios e caminhos padrão da aplicação."""
    RAIZ = Path(__file__).parent.resolve()
    DADOS = RAIZ / "dados"
    EXPORTACOES = RAIZ / "exportacoes"
    RELATORIOS = EXPORTACOES / "relatorios"
    GRAFICOS = EXPORTACOES / "graficos"
    LOGS = RAIZ / "logs"
    
    CSV_DADOS = DADOS / "clientes_sinteticos.csv"
    LOG_SISTEMA = LOGS / "sistema.log"


class ConfiguracaoSistema:
    """Informações gerais da aplicação."""
    NOME_APP = "MVP de Análise Preditiva para Seguros"
    VERSAO = "1.0.0"
    AUTOR = "Cristina Freitas / SCTECH"
    AVISO_EDUCACIONAL = (
        "⚠️ Este sistema utiliza dados sintéticos e foi desenvolvido exclusivamente "
        "para fins educacionais. Os resultados não devem ser usados para precificação "
        "ou tomada de decisão sobre apólices reais."
    )
