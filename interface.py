# -*- coding: utf-8 -*-
"""
interface.py — Interface Gráfica Tkinter (12 Abas Estruturadas)
===============================================================
Módulo responsável por construir e gerenciar a interface gráfica do sistema.

Estrutura das 12 Abas Exigidas na Especificação Final (Etapa 7):
    1. Visão Geral
    2. Base Sintética (Geração e Visualização da Tabela)
    3. Estatísticas (Métricas Descritivas)
    4. Análise Exploratória (Gráficos de Distribuição)
    5. Correlação (Matriz de Pearson e Heatmap)
    6. Preparação dos Dados (Divisão Treino/Teste e Normalização Z-score)
    7. Treinamento (Ajuste da Equação Normal)
    8. Avaliação (Métricas de Desempenho e Diagnóstico)
    9. Coeficientes (Pesos β e Equação Ajustada)
    10. Análise do Cliente (Simulação Individual)
    11. Console (Visualização do log, Limpar, Copiar e Exportar)
    12. Exportações (Exportação centralizada em CSV, JSON, PNG e TXT, Salvar/Carregar Modelo)
"""

import sys
import os
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from config import Cores, Fontes, ParametrosModelo, ConfiguracaoSistema
from gerador_base import GeradorBaseSintetica
from estatistica import AnalisadorEstatistico, AnalisadorCorrelacao
from predicao import PreparadorDados, GeradorPrevisao
from modelo import RegressaoLinearMultiplaManual
from validacoes import validar_parametros_geracao, validar_formulario_cliente
from exportacoes import GerenciadorExportacoes
from utils import (
    registrar_log,
    obter_mensagens_console_gui,
    limpar_mensagens_console_gui
)
from visualizacoes import (
    gerar_grafico_distribuicao,
    gerar_grafico_matriz_correlacao,
    gerar_grafico_real_vs_predito,
    gerar_grafico_residuos
)


class AplicacaoMVP(tk.Tk):
    """
    Janela principal e orquestradora da interface gráfica Tkinter.
    """

    def __init__(self):
        super().__init__()

        self.title(f"{ConfiguracaoSistema.NOME_APP} - v{ConfiguracaoSistema.VERSAO}")
        self.geometry("1200x780")
        self.minsize(980, 640)

        # Estado global da aplicação
        self.df_base: Optional[pd.DataFrame] = None
        self.analisador_estatistico: Optional[AnalisadorEstatistico] = None
        self.analisador_correlacao: Optional[AnalisadorCorrelacao] = None
        self.preparador: Optional[PreparadorDados] = None
        self.dados_preparados: Optional[Dict[str, Any]] = None
        self.modelos_treinados: Dict[str, RegressaoLinearMultiplaManual] = {}
        self.gerador_previsao: Optional[GeradorPrevisao] = None
        self.alvo_atual: str = "propensao_contratacao"

        self._configurar_estilos()
        self._construir_interface()

        registrar_log("Interface gráfica carregada com sucesso.", "INFO")
        self._gerar_base_inicial()

    def _configurar_estilos(self):
        """Configura os temas e estilos visuais (Dark Glassmorphism)."""
        self.style = ttk.Style(self)
        self.style.theme_use("clam")
        self.configure(bg=Cores.BG_DARK)

        self.style.configure("TNotebook", background=Cores.BG_DARK, borderwidth=0)
        self.style.configure(
            "TNotebook.Tab",
            background=Cores.TABLE_HEADER,
            foreground=Cores.TEXT_MUTED,
            font=Fontes.CORPO_BOLD,
            padding=[8, 5]
        )
        self.style.map(
            "TNotebook.Tab",
            background=[("selected", Cores.ACCENT_PRIMARY)],
            foreground=[("selected", Cores.TEXT_MAIN)]
        )

        self.style.configure("TFrame", background=Cores.BG_DARK)
        self.style.configure("Panel.TFrame", background=Cores.PANEL_BG)

        self.style.configure("TLabel", background=Cores.BG_DARK, foreground=Cores.TEXT_MAIN, font=Fontes.CORPO)
        self.style.configure("Panel.TLabel", background=Cores.PANEL_BG, foreground=Cores.TEXT_MAIN, font=Fontes.CORPO)
        self.style.configure("Titulo.TLabel", background=Cores.BG_DARK, foreground=Cores.ACCENT_PRIMARY, font=Fontes.TITULO_GRANDE)
        self.style.configure("Subtitulo.TLabel", background=Cores.PANEL_BG, foreground=Cores.TEXT_MAIN, font=Fontes.SUBTITULO)

        self.style.configure("Primary.TButton", background=Cores.ACCENT_PRIMARY, foreground=Cores.TEXT_MAIN, font=Fontes.CORPO_BOLD, borderwidth=0, padding=[10, 5])
        self.style.map("Primary.TButton", background=[("active", "#6a46d6")])

        self.style.configure("Success.TButton", background=Cores.ACCENT_SECONDARY, foreground=Cores.TEXT_MAIN, font=Fontes.CORPO_BOLD, borderwidth=0, padding=[10, 5])
        self.style.map("Success.TButton", background=[("active", "#229966")])

        self.style.configure("Treeview", background=Cores.PANEL_BG, foreground=Cores.TEXT_MAIN, fieldbackground=Cores.PANEL_BG, rowheight=24, font=Fontes.PEQUENA)
        self.style.configure("Treeview.Heading", background=Cores.TABLE_HEADER, foreground=Cores.TEXT_MAIN, font=Fontes.CORPO_BOLD)
        self.style.map("Treeview", background=[("selected", Cores.ACCENT_PRIMARY)])

    def _construir_interface(self):
        """Constrói a barra superior e o Notebook com 12 Abas Estruturadas."""
        header = ttk.Frame(self, style="TFrame")
        header.pack(fill=tk.X, padx=15, pady=8)

        lbl_tit = ttk.Label(header, text=ConfiguracaoSistema.NOME_APP, style="Titulo.TLabel")
        lbl_tit.pack(side=tk.LEFT)

        lbl_aviso = ttk.Label(
            header,
            text="⚠️ MVP Educacional — Estritamente Local (Sem Sklearn / APIs)",
            font=Fontes.PEQUENA,
            foreground=Cores.ACCENT_WARNING
        )
        lbl_aviso.pack(side=tk.RIGHT, pady=5)

        # Notebook
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # As 12 Abas
        self.aba_1 = ttk.Frame(self.notebook, style="TFrame")
        self.aba_2 = ttk.Frame(self.notebook, style="TFrame")
        self.aba_3 = ttk.Frame(self.notebook, style="TFrame")
        self.aba_4 = ttk.Frame(self.notebook, style="TFrame")
        self.aba_5 = ttk.Frame(self.notebook, style="TFrame")
        self.aba_6 = ttk.Frame(self.notebook, style="TFrame")
        self.aba_7 = ttk.Frame(self.notebook, style="TFrame")
        self.aba_8 = ttk.Frame(self.notebook, style="TFrame")
        self.aba_9 = ttk.Frame(self.notebook, style="TFrame")
        self.aba_10 = ttk.Frame(self.notebook, style="TFrame")
        self.aba_11 = ttk.Frame(self.notebook, style="TFrame")
        self.aba_12 = ttk.Frame(self.notebook, style="TFrame")

        self.notebook.add(self.aba_1, text="1. Visão Geral")
        self.notebook.add(self.aba_2, text="2. Base Sintética")
        self.notebook.add(self.aba_3, text="3. Estatísticas")
        self.notebook.add(self.aba_4, text="4. Análise Exploratória")
        self.notebook.add(self.aba_5, text="5. Correlação")
        self.notebook.add(self.aba_6, text="6. Preparação dos Dados")
        self.notebook.add(self.aba_7, text="7. Treinamento")
        self.notebook.add(self.aba_8, text="8. Avaliação")
        self.notebook.add(self.aba_9, text="9. Coeficientes")
        self.notebook.add(self.aba_10, text="10. Análise do Cliente")
        self.notebook.add(self.aba_11, text="11. Console")
        self.notebook.add(self.aba_12, text="12. Exportações")

        self._setup_aba_1_visao_geral()
        self._setup_aba_2_base_sintetica()
        self._setup_aba_3_estatisticas()
        self._setup_aba_4_exploratoria()
        self._setup_aba_5_correlacao()
        self._setup_aba_6_preparacao()
        self._setup_aba_7_treinamento()
        self._setup_aba_8_avaliacao()
        self._setup_aba_9_coeficientes()
        self._setup_aba_10_analise_cliente()
        self._setup_aba_11_console()
        self._setup_aba_12_exportacoes()

    # ============================================================
    # ABA 1 — VISÃO GERAL
    # ============================================================
    def _setup_aba_1_visao_geral(self):
        panel = ttk.Frame(self.aba_1, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        lbl = ttk.Label(panel, text="MVP de Análise Preditiva para Seguros", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=10)

        txt = tk.Text(panel, bg=Cores.PANEL_BG, fg=Cores.TEXT_MAIN, font=Fontes.CORPO, relief="flat", wrap="word")
        txt.pack(fill=tk.BOTH, expand=True, pady=10)

        conteudo = (
            f"{ConfiguracaoSistema.AVISO_EDUCACIONAL}\n\n"
            "OBJETIVO E CONTEXTO DE SEGUROS:\n"
            "Demonstrar a aplicação de métodos didáticos e profissionais de estatística e aprendizado de máquina "
            "com Regressão Linear Múltipla para prever comportamentos no setor de seguros:\n"
            "   • Propensão de Contratação (0 a 100%)\n"
            "   • Permanência Estimada do Cliente (em meses)\n"
            "   • Risco de Churn / Cancelamento (0 a 100%)\n\n"
            "DIFERENCIAL TÉCNICO:\n"
            "Toda a matemática (Normalização Z-Score, Equação Normal via Pseudoinversa β = (XᵀX)⁻¹Xᵀy, "
            "Métricas MAE, MSE, RMSE, R² e Persistência em JSON) foi implementada 100% MANUALMENTE com NumPy, "
            "sem utilizar Scikit-Learn ou bibliotecas prontas de Machine Learning.\n"
        )
        txt.insert("1.0", conteudo)
        txt.configure(state="disabled")

    # ============================================================
    # ABA 2 — BASE SINTÉTICA
    # ============================================================
    def _setup_aba_2_base_sintetica(self):
        panel = ttk.Frame(self.aba_2, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        lbl = ttk.Label(panel, text="Geração e Visualização da Base Sintética", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=5)

        f_cont = ttk.Frame(panel, style="Panel.TFrame")
        f_cont.pack(anchor="w", pady=5)

        ttk.Label(f_cont, text="Quantidade:", style="Panel.TLabel").grid(row=0, column=0, padx=5, pady=5)
        self.ent_qtd = ttk.Entry(f_cont, width=12)
        self.ent_qtd.insert(0, str(ParametrosModelo.QTD_CLIENTES_PADRAO))
        self.ent_qtd.grid(row=0, column=1, padx=5, pady=5)

        ttk.Label(f_cont, text="Semente (Seed):", style="Panel.TLabel").grid(row=0, column=2, padx=5, pady=5)
        self.ent_semente = ttk.Entry(f_cont, width=12)
        self.ent_semente.insert(0, str(ParametrosModelo.SEMENTE_PADRAO))
        self.ent_semente.grid(row=0, column=3, padx=5, pady=5)

        btn_g = ttk.Button(f_cont, text="⚡ Gerar Nova Base", style="Primary.TButton", command=self._acao_gerar_base)
        btn_g.grid(row=0, column=4, padx=15, pady=5)

        self.tree_dados = ttk.Treeview(panel, show="headings")
        self.tree_dados.pack(fill=tk.BOTH, expand=True, pady=10)

        sb_y = ttk.Scrollbar(self.tree_dados, orient="vertical", command=self.tree_dados.yview)
        self.tree_dados.configure(yscrollcommand=sb_y.set)
        sb_y.pack(side=tk.RIGHT, fill=tk.Y)

    def _acao_gerar_base(self):
        ok, params, msg_erro = validar_parametros_geracao(self.ent_qtd.get(), self.ent_semente.get())
        if not ok:
            messagebox.showerror("Erro de Validação", msg_erro, parent=self)
            return

        try:
            gerador = GeradorBaseSintetica(semente=params["semente"])
            self.df_base = gerador.gerar(quantidade=params["quantidade"])
            self.analisador_estatistico = AnalisadorEstatistico(self.df_base)
            self.analisador_correlacao = AnalisadorCorrelacao(self.df_base)
            self.preparador = None
            self.dados_preparados = None
            self.modelos_treinados.clear()
            self.gerador_previsao = None

            self._atualizar_todas_as_visoes()
            registrar_log(f"Nova base sintética com {len(self.df_base)} registros criada (Seed={params['semente']}).", "INFO")
            messagebox.showinfo("Sucesso", f"Base sintética com {len(self.df_base)} registros criada com sucesso!", parent=self)
        except Exception as e:
            registrar_log(f"Erro ao gerar base: {e}", "ERROR")
            messagebox.showerror("Erro na Geração", f"Ocorreu um erro ao gerar a base: {e}", parent=self)

    def _gerar_base_inicial(self):
        gerador = GeradorBaseSintetica(semente=ParametrosModelo.SEMENTE_PADRAO)
        self.df_base = gerador.gerar(quantidade=ParametrosModelo.QTD_CLIENTES_PADRAO)
        self.analisador_estatistico = AnalisadorEstatistico(self.df_base)
        self.analisador_correlacao = AnalisadorCorrelacao(self.df_base)
        self._atualizar_todas_as_visoes()

    def _renderizar_tabela_dados(self):
        if self.df_base is None:
            return
        self.tree_dados.delete(*self.tree_dados.get_children())
        colunas = list(self.df_base.columns)
        self.tree_dados["columns"] = colunas

        for col in colunas:
            self.tree_dados.heading(col, text=col)
            self.tree_dados.column(col, width=100, anchor="center")

        for idx, row in self.df_base.head(500).iterrows():
            self.tree_dados.insert("", "end", values=list(row))

    # ============================================================
    # ABA 3 — ESTATÍSTICAS DESCRITIVAS
    # ============================================================
    def _setup_aba_3_estatisticas(self):
        panel = ttk.Frame(self.aba_3, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        lbl = ttk.Label(panel, text="Estatísticas Descritivas (Calculadas Manualmente)", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=5)

        self.tree_stats = ttk.Treeview(panel, show="headings")
        self.tree_stats.pack(fill=tk.BOTH, expand=True, pady=5)

    def _renderizar_estatisticas(self):
        if self.analisador_estatistico is None:
            return
        resumo_df = self.analisador_estatistico.obter_resumo_tabular()
        self.tree_stats.delete(*self.tree_stats.get_children())
        cols = ["coluna", "contagem", "media", "mediana", "moda", "desvio_padrao", "minimo", "maximo", "assimetria", "curtose"]
        self.tree_stats["columns"] = cols

        for c in cols:
            self.tree_stats.heading(c, text=c.upper())
            self.tree_stats.column(c, width=95, anchor="center")

        for col_name, row in resumo_df.iterrows():
            vals = [
                col_name,
                int(row["contagem"]),
                f"{row['media']:.2f}",
                f"{row['mediana']:.2f}",
                f"{row['moda']:.2f}",
                f"{row['desvio_padrao']:.2f}",
                f"{row['minimo']:.2f}",
                f"{row['maximo']:.2f}",
                f"{row['assimetria']:.2f}",
                f"{row['curtose']:.2f}",
            ]
            self.tree_stats.insert("", "end", values=vals)

    # ============================================================
    # ABA 4 — ANÁLISE EXPLORATÓRIA (GRÁFICOS)
    # ============================================================
    def _setup_aba_4_exploratoria(self):
        panel = ttk.Frame(self.aba_4, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        f_top = ttk.Frame(panel, style="Panel.TFrame")
        f_top.pack(anchor="w", pady=5)

        ttk.Label(f_top, text="Selecione a Variável para Histograma:", style="Panel.TLabel").pack(side=tk.LEFT, padx=5)
        self.combo_var_exp = ttk.Combobox(f_top, values=ParametrosModelo.COLUNAS_PREDITORAS + ParametrosModelo.COLUNAS_ALVO, state="readonly", width=25)
        self.combo_var_exp.set("idade")
        self.combo_var_exp.pack(side=tk.LEFT, padx=5)
        self.combo_var_exp.bind("<<ComboboxSelected>>", lambda e: self._renderizar_grafico_exploratorio())

        self.f_exp_chart = ttk.Frame(panel, style="Panel.TFrame")
        self.f_exp_chart.pack(fill=tk.BOTH, expand=True, pady=5)

    def _renderizar_grafico_exploratorio(self):
        for w in self.f_exp_chart.winfo_children():
            w.destroy()
        if self.df_base is None:
            return
        col = self.combo_var_exp.get()
        fig = gerar_grafico_distribuicao(self.df_base, col)
        canvas = FigureCanvasTkAgg(fig, master=self.f_exp_chart)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ============================================================
    # ABA 5 — CORRELAÇÃO DE PEARSON
    # ============================================================
    def _setup_aba_5_correlacao(self):
        panel = ttk.Frame(self.aba_5, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        f_left = ttk.Frame(panel, style="Panel.TFrame")
        f_left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        lbl = ttk.Label(f_left, text="Top Pares Correlacionados", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=5)

        self.tree_corr = ttk.Treeview(f_left, show="headings")
        self.tree_corr.pack(fill=tk.BOTH, expand=True, pady=5)

        self.f_heatmap = ttk.Frame(panel, style="Panel.TFrame")
        self.f_heatmap.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)

    def _renderizar_correlacao(self):
        if self.analisador_correlacao is None:
            return
        pares = self.analisador_correlacao.pares_mais_correlacionados(n=10)
        self.tree_corr.delete(*self.tree_corr.get_children())
        cols = ["var1", "var2", "r", "interpretacao"]
        self.tree_corr["columns"] = cols

        self.tree_corr.heading("var1", text="Var 1")
        self.tree_corr.heading("var2", text="Var 2")
        self.tree_corr.heading("r", text="r")
        self.tree_corr.heading("interpretacao", text="Grau")

        for p in pares:
            self.tree_corr.insert("", "end", values=[p["var1"], p["var2"], f"{p['r']:.3f}", p["interpretacao"]])

        # Heatmap Matplotlib
        for w in self.f_heatmap.winfo_children():
            w.destroy()
        matriz = self.analisador_correlacao.calcular_matriz()
        fig = gerar_grafico_matriz_correlacao(matriz)
        canvas = FigureCanvasTkAgg(fig, master=self.f_heatmap)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ============================================================
    # ABA 6 — PREPARAÇÃO DOS DADOS
    # ============================================================
    def _setup_aba_6_preparacao(self):
        panel = ttk.Frame(self.aba_6, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        lbl = ttk.Label(panel, text="Divisão Treino/Teste e Normalização Z-Score (Anti-Leakage)", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=5)

        btn_prep = ttk.Button(panel, text="⚙️ Processar Preparação dos Dados (80% Treino / 20% Teste)", style="Primary.TButton", command=self._acao_preparar_dados)
        btn_prep.pack(anchor="w", pady=10)

        self.txt_prep_details = tk.Text(panel, bg=Cores.PANEL_BG, fg=Cores.TEXT_MAIN, font=Fontes.MONOSPACED, height=15, relief="flat")
        self.txt_prep_details.pack(fill=tk.BOTH, expand=True, pady=10)

    def _acao_preparar_dados(self):
        if self.df_base is None:
            messagebox.showwarning("Aviso", "Gere a base sintética primeiro.", parent=self)
            return

        try:
            self.preparador = PreparadorDados(proporcao_teste=ParametrosModelo.PROPORCAO_TESTE_PADRAO, semente=ParametrosModelo.SEMENTE_PADRAO)
            self.dados_preparados = self.preparador.preparar(self.df_base, alvo=self.alvo_atual)

            params_norm = self.dados_preparados["params_normalizacao"]
            registrar_log(f"Dados preparados para o alvo '{self.alvo_atual}' sem Data Leakage.", "INFO")

            self.txt_prep_details.config(state="normal")
            self.txt_prep_details.delete("1.0", tk.END)

            resumo_text = f"=== PARÂMETROS DE NORMALIZAÇÃO Z-SCORE (TREINO APENAS) ===\n\n"
            for col, media, desvio in zip(params_norm["colunas"], params_norm["medias"], params_norm["desvios"]):
                resumo_text += f" • {col:28s} -> Média: {media:10.4f} | Desvio: {desvio:10.4f}\n"

            resumo_text += f"\n✓ Formato X_treino: {self.dados_preparados['X_treino'].shape}\n"
            resumo_text += f"✓ Formato X_teste : {self.dados_preparados['X_teste'].shape}\n"

            self.txt_prep_details.insert("1.0", resumo_text)
            self.txt_prep_details.config(state="disabled")
            messagebox.showinfo("Sucesso", "Dados preparados e normalizados com sucesso (Sem Data Leakage)!", parent=self)
        except Exception as e:
            registrar_log(f"Erro na preparação: {e}", "ERROR")
            messagebox.showerror("Erro na Preparação", f"Falha ao preparar dados: {e}", parent=self)

    # ============================================================
    # ABA 7 — TREINAMENTO
    # ============================================================
    def _setup_aba_7_treinamento(self):
        panel = ttk.Frame(self.aba_7, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        lbl = ttk.Label(panel, text="Treinamento Manual via Equação Normal", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=5)

        f_alvo = ttk.Frame(panel, style="Panel.TFrame")
        f_alvo.pack(anchor="w", pady=10)

        ttk.Label(f_alvo, text="Selecione a Variável-Alvo:", style="Panel.TLabel").pack(side=tk.LEFT, padx=5)
        self.combo_alvo = ttk.Combobox(f_alvo, values=ParametrosModelo.COLUNAS_ALVO, state="readonly", width=25)
        self.combo_alvo.set(self.alvo_atual)
        self.combo_alvo.pack(side=tk.LEFT, padx=5)
        self.combo_alvo.bind("<<ComboboxSelected>>", self._on_trocar_alvo)

        btn_treinar = ttk.Button(panel, text="🧠 Ajustar Modelo (Equação Normal β = pinv(XᵀX)Xᵀy)", style="Success.TButton", command=self._acao_treinar_modelo)
        btn_treinar.pack(anchor="w", pady=15)

        self.lbl_status_treino = ttk.Label(panel, text="", style="Panel.TLabel", foreground=Cores.ACCENT_SECONDARY)
        self.lbl_status_treino.pack(anchor="w", pady=5)

    def _on_trocar_alvo(self, event):
        self.alvo_atual = self.combo_alvo.get()

    def _acao_treinar_modelo(self):
        if self.df_base is None:
            messagebox.showwarning("Aviso", "Gere a base sintética primeiro.", parent=self)
            return

        try:
            if self.preparador is None:
                self.preparador = PreparadorDados(proporcao_teste=ParametrosModelo.PROPORCAO_TESTE_PADRAO, semente=ParametrosModelo.SEMENTE_PADRAO)

            self.dados_preparados = self.preparador.preparar(self.df_base, alvo=self.alvo_atual)

            modelo = RegressaoLinearMultiplaManual(nome_alvo=self.alvo_atual)
            modelo.treinar(
                self.dados_preparados["X_treino"],
                self.dados_preparados["y_treino"],
                nomes_features=self.dados_preparados["colunas_preditoras"]
            )

            self.modelos_treinados[self.alvo_atual] = modelo
            self.gerador_previsao = GeradorPrevisao(self.preparador, self.modelos_treinados)

            self._atualizar_visoes_modelo()
            registrar_log(f"Modelo para '{self.alvo_atual}' treinado via Equação Normal.", "INFO")
            self.lbl_status_treino.config(text=f"✅ Modelo para '{self.alvo_atual}' treinado com sucesso!")
            messagebox.showinfo("Sucesso", f"Modelo de Regressão Linear para '{self.alvo_atual}' treinado!", parent=self)
        except Exception as e:
            registrar_log(f"Erro no treinamento: {e}", "ERROR")
            messagebox.showerror("Erro no Treinamento", f"Falha ao treinar modelo: {e}", parent=self)

    # ============================================================
    # ABA 8 — AVALIAÇÃO DO MODELO
    # ============================================================
    def _setup_aba_8_avaliacao(self):
        panel = ttk.Frame(self.aba_8, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        f_left = ttk.Frame(panel, style="Panel.TFrame")
        f_left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        lbl = ttk.Label(f_left, text="Métricas de Avaliação (Treino vs Teste)", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=5)

        self.txt_metricas = tk.Text(f_left, bg=Cores.PANEL_BG, fg=Cores.TEXT_MAIN, font=Fontes.MONOSPACED, relief="flat", width=45)
        self.txt_metricas.pack(fill=tk.BOTH, expand=True, pady=5)

        self.f_eval_chart = ttk.Frame(panel, style="Panel.TFrame")
        self.f_eval_chart.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)

    def _renderizar_metricas(self):
        for w in self.f_eval_chart.winfo_children():
            w.destroy()

        if self.alvo_atual not in self.modelos_treinados or self.dados_preparados is None:
            self.txt_metricas.config(state="normal")
            self.txt_metricas.delete("1.0", tk.END)
            self.txt_metricas.insert("1.0", "Treine o modelo na Aba 7 para visualizar as métricas.")
            self.txt_metricas.config(state="disabled")
            return

        modelo = self.modelos_treinados[self.alvo_atual]
        y_prev_tr = modelo.prever(self.dados_preparados["X_treino"])
        y_prev_te = modelo.prever(self.dados_preparados["X_teste"])

        m_tr = modelo.calcular_metricas(self.dados_preparados["y_treino"], y_prev_tr)
        m_te = modelo.calcular_metricas(self.dados_preparados["y_teste"], y_prev_te)

        texto = (
            f"=== ALVO: {self.alvo_atual.upper()} ===\n\n"
            f"📊 TREINO (N = {m_tr['n']}):\n"
            f"   • R²  : {m_tr['r2']:.4f}\n"
            f"   • MAE : {m_tr['mae']:.4f}\n"
            f"   • MSE : {m_tr['mse']:.4f}\n"
            f"   • RMSE: {m_tr['rmse']:.4f}\n\n"
            f"🧪 TESTE (N = {m_te['n']}):\n"
            f"   • R²  : {m_te['r2']:.4f}\n"
            f"   • MAE : {m_te['mae']:.4f}\n"
            f"   • MSE : {m_te['mse']:.4f}\n"
            f"   • RMSE: {m_te['rmse']:.4f}\n"
        )
        self.txt_metricas.config(state="normal")
        self.txt_metricas.delete("1.0", tk.END)
        self.txt_metricas.insert("1.0", texto)
        self.txt_metricas.config(state="disabled")

        # Gráfico Real vs Predito
        fig = gerar_grafico_real_vs_predito(self.dados_preparados["y_teste"], y_prev_te, self.alvo_atual)
        canvas = FigureCanvasTkAgg(fig, master=self.f_eval_chart)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ============================================================
    # ABA 9 — COEFICIENTES E PESOS
    # ============================================================
    def _setup_aba_9_coeficientes(self):
        panel = ttk.Frame(self.aba_9, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        lbl = ttk.Label(panel, text="Equação Linear e Coeficientes (β)", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=5)

        self.txt_coefs = tk.Text(panel, bg=Cores.PANEL_BG, fg=Cores.TEXT_MAIN, font=Fontes.MONOSPACED, relief="flat")
        self.txt_coefs.pack(fill=tk.BOTH, expand=True, pady=10)

    def _renderizar_coeficientes(self):
        if self.alvo_atual not in self.modelos_treinados:
            self.txt_coefs.config(state="normal")
            self.txt_coefs.delete("1.0", tk.END)
            self.txt_coefs.insert("1.0", "Nenhum modelo treinado para o alvo atual. Acesse a Aba 7 e treine o modelo.")
            self.txt_coefs.config(state="disabled")
            return

        modelo = self.modelos_treinados[self.alvo_atual]
        self.txt_coefs.config(state="normal")
        self.txt_coefs.delete("1.0", tk.END)
        self.txt_coefs.insert("1.0", modelo.resumo())
        self.txt_coefs.config(state="disabled")

    # ============================================================
    # ABA 10 — ANÁLISE DO CLIENTE
    # ============================================================
    def _setup_aba_10_analise_cliente(self):
        panel = ttk.Frame(self.aba_10, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        lbl = ttk.Label(panel, text="Simulação e Análise Preditiva Individual", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=5)

        f_form = ttk.Frame(panel, style="Panel.TFrame")
        f_form.pack(anchor="w", pady=10)

        self.entries_cliente = {}
        campos = [
            ("idade", "Idade (18 - 100):", "35"),
            ("renda_codigo", "Código Renda (1=Baixa ... 5=Muito Alta):", "3"),
            ("tempo_emprego", "Tempo Emprego em anos (0 - 60):", "5"),
            ("possui_imovel", "Possui Imóvel (0=Não, 1=Sim):", "1"),
            ("possui_veiculo", "Possui Veículo (0=Não, 1=Sim):", "1"),
            ("credito_score", "Score de Crédito (1=Ruim ... 4=Excelente):", "3"),
            ("quantidade_filhos", "Quantidade de Filhos (0 - 15):", "1"),
            ("possui_seguro", "Já tem Seguro Ativo (0=Não, 1=Sim):", "1"),
            ("quantidade_seguros_ativos", "Quantidade Seguros Ativos (0 - 10):", "1"),
        ]

        for idx, (ch, rot, def_val) in enumerate(campos):
            r = idx // 2
            c = (idx % 2) * 2
            ttk.Label(f_form, text=rot, style="Panel.TLabel").grid(row=r, column=c, padx=5, pady=4, sticky="w")
            ent = ttk.Entry(f_form, width=12)
            ent.insert(0, def_val)
            ent.grid(row=r, column=c+1, padx=5, pady=4)
            self.entries_cliente[ch] = ent

        btn_simular = ttk.Button(panel, text="🎯 Calcular Previsões do Cliente", style="Success.TButton", command=self._acao_simular_cliente)
        btn_simular.pack(anchor="w", pady=10)

        self.txt_res_previsao = tk.Text(panel, bg=Cores.PANEL_BG, fg=Cores.TEXT_MAIN, font=Fontes.MONOSPACED, height=8, relief="flat")
        self.txt_res_previsao.pack(fill=tk.BOTH, expand=True, pady=5)

    def _acao_simular_cliente(self):
        if not self.modelos_treinados:
            messagebox.showwarning("Aviso", "Treine ao menos um modelo na Aba 7 antes de prever.", parent=self)
            return

        dados_raw = {k: v.get() for k, v in self.entries_cliente.items()}
        ok, dados_conv, msg_err = validar_formulario_cliente(dados_raw)
        if not ok:
            messagebox.showerror("Erro de Validação", msg_err, parent=self)
            return

        try:
            res_prev = self.gerador_previsao.prever(dados_conv)
            registrar_log("Previsão individual de cliente realizada.", "INFO")
            
            texto = "=== RESULTADO DA SIMULAÇÃO PREDITIVA DO CLIENTE ===\n\n"
            for alvo, info in res_prev.items():
                if alvo == "registro_normalizado":
                    continue
                val = info["previsao"]
                texto += f" • {alvo.upper():25s}: {val:8.2f}\n"

            self.txt_res_previsao.config(state="normal")
            self.txt_res_previsao.delete("1.0", tk.END)
            self.txt_res_previsao.insert("1.0", texto)
            self.txt_res_previsao.config(state="disabled")

        except Exception as e:
            registrar_log(f"Erro na simulação do cliente: {e}", "ERROR")
            messagebox.showerror("Erro na Previsão", f"Falha ao gerar previsão: {e}", parent=self)

    # ============================================================
    # ABA 11 — CONSOLE (LOGS DO SISTEMA)
    # ============================================================
    def _setup_aba_11_console(self):
        panel = ttk.Frame(self.aba_11, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        lbl = ttk.Label(panel, text="Console de Execução e Logs do Sistema (logs/sistema.log)", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=5)

        f_btns = ttk.Frame(panel, style="Panel.TFrame")
        f_btns.pack(anchor="w", pady=5)

        ttk.Button(f_btns, text="🔄 Atualizar Logs", style="Primary.TButton", command=self._atualizar_console).pack(side=tk.LEFT, padx=5)
        ttk.Button(f_btns, text="📋 Copiar Logs", style="Primary.TButton", command=self._copiar_console).pack(side=tk.LEFT, padx=5)
        ttk.Button(f_btns, text="🧹 Limpar Console", style="Primary.TButton", command=self._limpar_console).pack(side=tk.LEFT, padx=5)

        self.txt_console = tk.Text(panel, bg="#11111b", fg="#a6adc8", font=Fontes.MONOSPACED, relief="flat")
        self.txt_console.pack(fill=tk.BOTH, expand=True, pady=10)
        self._atualizar_console()

    def _atualizar_console(self):
        msgs = obter_mensagens_console_gui()
        self.txt_console.config(state="normal")
        self.txt_console.delete("1.0", tk.END)
        self.txt_console.insert("1.0", "\n".join(msgs))
        self.txt_console.see(tk.END)
        self.txt_console.config(state="disabled")

    def _copiar_console(self):
        self.clipboard_clear()
        self.clipboard_append(self.txt_console.get("1.0", tk.END))
        messagebox.showinfo("Sucesso", "Conteúdo do console copiado para a área de transferência!", parent=self)

    def _limpar_console(self):
        limpar_mensagens_console_gui()
        self._atualizar_console()

    # ============================================================
    # ABA 12 — EXPORTAÇÕES CENTRALIZADAS & PERSISTÊNCIA
    # ============================================================
    def _setup_aba_12_exportacoes(self):
        panel = ttk.Frame(self.aba_12, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        lbl = ttk.Label(panel, text="Painel de Exportações e Gerenciamento de Modelos", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=10)

        f_grid = ttk.Frame(panel, style="Panel.TFrame")
        f_grid.pack(fill=tk.BOTH, expand=True, pady=10)

        # Coluna 1 — Exportar Dados e Relatórios
        f_c1 = ttk.LabelFrame(f_grid, text=" Exportar Dados e Artefatos ", style="Panel.TFrame")
        f_c1.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        ttk.Button(f_c1, text="📁 Exportar Base Sintética (CSV)", style="Primary.TButton", command=self._exp_csv).pack(fill=tk.X, padx=15, pady=8)
        ttk.Button(f_c1, text="📊 Exportar Estatísticas (JSON)", style="Primary.TButton", command=self._exp_estatisticas_json).pack(fill=tk.X, padx=15, pady=8)
        ttk.Button(f_c1, text="📄 Exportar Relatório Técnico (TXT)", style="Primary.TButton", command=self._exp_relatorio_txt).pack(fill=tk.X, padx=15, pady=8)
        ttk.Button(f_c1, text="🖼️ Exportar Gráfico Atual (PNG)", style="Primary.TButton", command=self._exp_grafico_png).pack(fill=tk.X, padx=15, pady=8)

        # Coluna 2 — Persistência Sem Joblib (Salvar / Carregar Modelo em JSON)
        f_c2 = ttk.LabelFrame(f_grid, text=" Persistência do Modelo (JSON) ", style="Panel.TFrame")
        f_c2.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")

        ttk.Button(f_c2, text="💾 Salvar Modelo & Parâmetros em JSON", style="Success.TButton", command=self._exp_salvar_modelo).pack(fill=tk.X, padx=15, pady=8)
        ttk.Button(f_c2, text="📂 Carregar Modelo de JSON", style="Success.TButton", command=self._exp_carregar_modelo).pack(fill=tk.X, padx=15, pady=8)

    def _exp_csv(self):
        if self.df_base is None:
            messagebox.showwarning("Aviso", "Base de dados não inicializada.", parent=self)
            return
        dest = GerenciadorExportacoes.exportar_csv_base(self.df_base)
        registrar_log(f"Base sintética exportada para CSV em: {dest}", "INFO")
        messagebox.showinfo("Exportado", f"Base salva com sucesso em:\n{dest}", parent=self)

    def _exp_estatisticas_json(self):
        if self.analisador_estatistico is None:
            messagebox.showwarning("Aviso", "Estatísticas não calculadas.", parent=self)
            return
        stats = self.analisador_estatistico.calcular_todas()
        dest = GerenciadorExportacoes.exportar_estatisticas_json(stats)
        registrar_log(f"Estatísticas exportadas para JSON em: {dest}", "INFO")
        messagebox.showinfo("Exportado", f"Estatísticas salvas em:\n{dest}", parent=self)

    def _exp_relatorio_txt(self):
        if self.alvo_atual not in self.modelos_treinados:
            messagebox.showwarning("Aviso", "Treine o modelo antes de gerar o relatório.", parent=self)
            return
        mod = self.modelos_treinados[self.alvo_atual]
        texto = f"{ConfiguracaoSistema.AVISO_EDUCACIONAL}\n\n" + mod.resumo()
        dest = GerenciadorExportacoes.exportar_relatorio_texto(texto)
        registrar_log(f"Relatório textual exportado em: {dest}", "INFO")
        messagebox.showinfo("Exportado", f"Relatório salvo em:\n{dest}", parent=self)

    def _exp_grafico_png(self):
        if self.df_base is None:
            messagebox.showwarning("Aviso", "Gere a base sintética primeiro.", parent=self)
            return
        fig = gerar_grafico_distribuicao(self.df_base, "idade")
        dest = GerenciadorExportacoes.exportar_grafico_png(fig, "grafico_distribuicao_idade.png")
        registrar_log(f"Gráfico exportado para PNG em: {dest}", "INFO")
        messagebox.showinfo("Exportado", f"Gráfico PNG salvo em:\n{dest}", parent=self)

    def _exp_salvar_modelo(self):
        if self.alvo_atual not in self.modelos_treinados or self.dados_preparados is None:
            messagebox.showwarning("Aviso", "Treine o modelo antes de salvá-lo.", parent=self)
            return
        mod = self.modelos_treinados[self.alvo_atual]
        params_norm = self.dados_preparados["params_normalizacao"]
        dest = GerenciadorExportacoes.salvar_modelo_parametros_json(mod, params_norm)
        registrar_log(f"Modelo JSON salvo em: {dest}", "INFO")
        messagebox.showinfo("Modelo Salvo", f"Modelo e parâmetros salvos em JSON em:\n{dest}", parent=self)

    def _exp_carregar_modelo(self):
        caminho = filedialog.askopenfilename(
            title="Selecione o Arquivo JSON do Modelo",
            filetypes=[("Arquivos JSON", "*.json")],
            parent=self
        )
        if not caminho:
            return

        ok, mod, params_norm, msg_err = GerenciadorExportacoes.carregar_modelo_parametros_json(caminho)
        if not ok:
            registrar_log(f"Erro ao carregar modelo: {msg_err}", "ERROR")
            messagebox.showerror("Erro ao Carregar Modelo", msg_err, parent=self)
            return

        # Restaura modelo no estado
        self.alvo_atual = mod._alvo
        self.modelos_treinados[self.alvo_atual] = mod
        self.combo_alvo.set(self.alvo_atual)

        # Mock de preparador com os parâmetros restaurados do JSON
        if self.preparador is None:
            self.preparador = PreparadorDados(proporcao_teste=ParametrosModelo.PROPORCAO_TESTE_PADRAO, semente=ParametrosModelo.SEMENTE_PADRAO)
            if self.df_base is not None:
                self.dados_preparados = self.preparador.preparar(self.df_base, alvo=self.alvo_atual)

        self.gerador_previsao = GeradorPrevisao(self.preparador, self.modelos_treinados)
        self._atualizar_visoes_modelo()
        registrar_log(f"Modelo para '{self.alvo_atual}' restaurado do JSON com sucesso.", "INFO")
        messagebox.showinfo("Modelo Restaurado", f"Modelo para '{self.alvo_atual}' restaurado com sucesso do JSON!", parent=self)

    # ============================================================
    # ATUALIZAÇÃO GERAL DE VISÕES
    # ============================================================
    def _atualizar_todas_as_visoes(self):
        self._renderizar_tabela_dados()
        self._renderizar_estatisticas()
        self._renderizar_correlacao()
        self._renderizar_grafico_exploratorio()
        self._atualizar_visoes_modelo()

    def _atualizar_visoes_modelo(self):
        self._renderizar_coeficientes()
        self._renderizar_metricas()
        self._atualizar_console()


if __name__ == "__main__":
    app = AplicacaoMVP()
    app.mainloop()
