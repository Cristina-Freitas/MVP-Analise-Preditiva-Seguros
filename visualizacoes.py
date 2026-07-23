# -*- coding: utf-8 -*-
"""
visualizacoes.py — Gráficos Matplotlib Integrados ao Tkinter
============================================================
Módulo responsável por gerar visualizações gráficas didáticas e limpas
usando Matplotlib, preparadas para incorporação em janelas Tkinter via FigureCanvasTkAgg.

Responsabilidade única: transformar dados estatísticos e resultados do modelo
em objetos matplotlib Figure de alto nível.
"""

from typing import Tuple, List, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from config import Cores


def criar_estilo_escuro():
    """Configura o estilo escuro elegante padrão para todas as figuras Matplotlib."""
    plt.rcParams.update({
        "figure.facecolor": Cores.PANEL_BG,
        "axes.facecolor": Cores.PANEL_BG,
        "axes.edgecolor": Cores.BORDER,
        "axes.labelcolor": Cores.TEXT_MAIN,
        "xtick.color": Cores.TEXT_MUTED,
        "ytick.color": Cores.TEXT_MUTED,
        "text.color": Cores.TEXT_MAIN,
        "grid.color": Cores.BORDER,
        "grid.alpha": 0.3,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    })


criar_estilo_escuro()


def gerar_grafico_distribuicao(df: pd.DataFrame, coluna: str) -> Figure:
    """
    Gera um histograma com curva de densidade estimada da variável selecionada.
    """
    fig = Figure(figsize=(6, 4), dpi=100)
    ax = fig.add_subplot(111)
    
    valores = df[coluna].dropna().to_numpy(dtype=float)
    
    n, bins, patches = ax.hist(
        valores, bins=15, color=Cores.ACCENT_PRIMARY, alpha=0.7, edgecolor=Cores.BORDER, density=False
    )
    
    ax.set_title(f"Distribuição de Frequência: {coluna.upper()}", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(coluna, fontsize=10)
    ax.set_ylabel("Frequência Absoluta", fontsize=10)
    ax.grid(True, linestyle="--")
    fig.tight_layout()
    return fig


def gerar_grafico_matriz_correlacao(matriz_corr: pd.DataFrame) -> Figure:
    """
    Gera um mapa de calor (heatmap) elegante da matriz de correlação de Pearson.
    """
    fig = Figure(figsize=(7, 5), dpi=100)
    ax = fig.add_subplot(111)
    
    data = matriz_corr.to_numpy()
    colunas = list(matriz_corr.columns)
    
    cax = ax.matshow(data, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
    
    ax.set_xticks(range(len(colunas)))
    ax.set_yticks(range(len(colunas)))
    ax.set_xticklabels(colunas, rotation=45, ha="left", fontsize=8)
    ax.set_yticklabels(colunas, fontsize=8)
    
    # Anota os valores das células
    for i in range(len(colunas)):
        for j in range(len(colunas)):
            val = data[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if abs(val) > 0.5 else "black", fontsize=7)

    ax.set_title("Matriz de Correlação de Pearson", fontsize=11, fontweight="bold", pad=25)
    fig.tight_layout()
    return fig


def gerar_grafico_real_vs_predito(y_real: np.ndarray, y_previsto: np.ndarray, alvo: str) -> Figure:
    """
    Gera um gráfico de dispersão comparando os Valores Reais vs. Valores Previstos pelo Modelo.
    A linha diagonal perfeita (y = x) representa a previsão ideal.
    """
    fig = Figure(figsize=(6, 4), dpi=100)
    ax = fig.add_subplot(111)
    
    ax.scatter(y_real, y_previsto, color=Cores.ACCENT_PRIMARY, alpha=0.6, edgecolors="none", label="Amostras de Teste")
    
    # Linha ideal de 45 graus
    val_min = min(float(np.min(y_real)), float(np.min(y_previsto)))
    val_max = max(float(np.max(y_real)), float(np.max(y_previsto)))
    ax.plot([val_min, val_max], [val_min, val_max], color=Cores.ACCENT_DANGER, linestyle="--", linewidth=2, label="Previsão Perfeita (y = x)")
    
    ax.set_title(f"Real vs. Predito: {alvo.upper()}", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Valor Real", fontsize=10)
    ax.set_ylabel("Valor Predito", fontsize=10)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, linestyle="--")
    fig.tight_layout()
    return fig


def gerar_grafico_residuos(y_previsto: np.ndarray, residuos: np.ndarray) -> Figure:
    """
    Gera um gráfico de resíduos (Erros = Real - Predito vs. Valor Predito)
    para verificar homocedasticidade e padrões nos erros.
    """
    fig = Figure(figsize=(6, 4), dpi=100)
    ax = fig.add_subplot(111)
    
    ax.scatter(y_previsto, residuos, color=Cores.ACCENT_SECONDARY, alpha=0.6, edgecolors="none")
    ax.axhline(0, color=Cores.ACCENT_WARNING, linestyle="--", linewidth=1.5, label="Resíduo Zero")
    
    ax.set_title("Análise de Resíduos (Homocedasticidade)", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Valor Predito (ŷ)", fontsize=10)
    ax.set_ylabel("Resíduo (y - ŷ)", fontsize=10)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, linestyle="--")
    fig.tight_layout()
    return fig
