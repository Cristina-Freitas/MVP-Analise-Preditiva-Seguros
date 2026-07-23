# -*- coding: utf-8 -*-
"""
interface.py — Interface Gráfica Tkinter (12 Abas)
===================================================
Módulo responsável por construir e gerenciar a interface gráfica do sistema.

Responsabilidade única: receber entradas do usuário, invocar os módulos
de lógica de negócio (gerador, estatistica, predicao, modelo, visualizacoes, validacoes)
e apresentar os resultados e gráficos de forma didática e elegante.
"""

import sys
import tkinter as tk
from tkinter import ttk, messagebox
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
from visualizacoes import (
    gerar_grafico_distribuicao,
    gerar_grafico_matriz_correlacao,
    gerar_grafico_real_vs_predito,
    gerar_grafico_residuos
)


class AplicacaoMVP(tk.Tk):
    """
    Janela principal e orquestradora do sistema desktop Tkinter.
    """

    def __init__(self):
        super().__init__()

        self.title(f"{ConfiguracaoSistema.NOME_APP} - v{ConfiguracaoSistema.VERSAO}")
        self.geometry("1180x760")
        self.minsize(980, 640)

        # Estado global da aplicação (compartilhado entre abas)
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

        # Gera uma base inicial padrão para permitir navegação imediata
        self._gerar_base_inicial()

    def _configurar_estilos(self):
        """Configura os temas e estilos dos widgets ttk."""
        self.style = ttk.Style(self)
        self.style.theme_use("clam")

        self.configure(bg=Cores.BG_DARK)

        # Notebook (Abas)
        self.style.configure(
            "TNotebook",
            background=Cores.BG_DARK,
            borderwidth=0
        )
        self.style.configure(
            "TNotebook.Tab",
            background=Cores.TABLE_HEADER,
            foreground=Cores.TEXT_MUTED,
            font=Fontes.CORPO_BOLD,
            padding=[10, 6]
        )
        self.style.map(
            "TNotebook.Tab",
            background=[("selected", Cores.ACCENT_PRIMARY)],
            foreground=[("selected", Cores.TEXT_MAIN)]
        )

        # Frames e Rótulos
        self.style.configure("TFrame", background=Cores.BG_DARK)
        self.style.configure("Panel.TFrame", background=Cores.PANEL_BG)
        
        self.style.configure("TLabel", background=Cores.BG_DARK, foreground=Cores.TEXT_MAIN, font=Fontes.CORPO)
        self.style.configure("Panel.TLabel", background=Cores.PANEL_BG, foreground=Cores.TEXT_MAIN, font=Fontes.CORPO)
        self.style.configure("Titulo.TLabel", background=Cores.BG_DARK, foreground=Cores.ACCENT_PRIMARY, font=Fontes.TITULO_GRANDE)
        self.style.configure("Subtitulo.TLabel", background=Cores.PANEL_BG, foreground=Cores.TEXT_MAIN, font=Fontes.SUBTITULO)

        # Botões
        self.style.configure(
            "Primary.TButton",
            background=Cores.ACCENT_PRIMARY,
            foreground=Cores.TEXT_MAIN,
            font=Fontes.CORPO_BOLD,
            borderwidth=0,
            padding=[12, 6]
        )
        self.style.map("Primary.TButton", background=[("active", "#6a46d6")])

        self.style.configure(
            "Success.TButton",
            background=Cores.ACCENT_SECONDARY,
            foreground=Cores.TEXT_MAIN,
            font=Fontes.CORPO_BOLD,
            borderwidth=0,
            padding=[12, 6]
        )
        self.style.map("Success.TButton", background=[("active", "#229966")])

        # Treeview (Tabelas)
        self.style.configure(
            "Treeview",
            background=Cores.PANEL_BG,
            foreground=Cores.TEXT_MAIN,
            fieldbackground=Cores.PANEL_BG,
            rowheight=24,
            font=Fontes.PEQUENA
        )
        self.style.configure(
            "Treeview.Heading",
            background=Cores.TABLE_HEADER,
            foreground=Cores.TEXT_MAIN,
            font=Fontes.CORPO_BOLD
        )
        self.style.map("Treeview", background=[("selected", Cores.ACCENT_PRIMARY)])

    def _construir_interface(self):
        """Constrói o layout com título e o container Notebook com 12 abas."""
        # Top Header
        header_frame = ttk.Frame(self, style="TFrame")
        header_frame.pack(fill=tk.X, padx=15, pady=10)

        lbl_titulo = ttk.Label(header_frame, text=ConfiguracaoSistema.NOME_APP, style="Titulo.TLabel")
        lbl_titulo.pack(side=tk.LEFT)

        lbl_aviso = ttk.Label(
            header_frame,
            text="⚠️ MVP Educacional — Estritamente Local (Sem Sklearn / APIs)",
            font=Fontes.PEQUENA,
            foreground=Cores.ACCENT_WARNING
        )
        lbl_aviso.pack(side=tk.RIGHT, pady=5)

        # Notebook das Abas
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # 12 Abas do MVP
        self.aba_visao_geral = ttk.Frame(self.notebook, style="TFrame")
        self.aba_geracao = ttk.Frame(self.notebook, style="TFrame")
        self.aba_tabela = ttk.Frame(self.notebook, style="TFrame")
        self.aba_estatistica = ttk.Frame(self.notebook, style="TFrame")
        self.aba_correlacao = ttk.Frame(self.notebook, style="TFrame")
        self.aba_preparacao = ttk.Frame(self.notebook, style="TFrame")
        self.aba_treinamento = ttk.Frame(self.notebook, style="TFrame")
        self.aba_coeficientes = ttk.Frame(self.notebook, style="TFrame")
        self.aba_metricas = ttk.Frame(self.notebook, style="TFrame")
        self.aba_previsao = ttk.Frame(self.notebook, style="TFrame")
        self.aba_graficos = ttk.Frame(self.notebook, style="TFrame")
        self.aba_ajuda = ttk.Frame(self.notebook, style="TFrame")

        self.notebook.add(self.aba_visao_geral, text="1. Visão Geral")
        self.notebook.add(self.aba_geracao, text="2. Gerar Base")
        self.notebook.add(self.aba_tabela, text="3. Tabela de Dados")
        self.notebook.add(self.aba_estatistica, text="4. Estatística")
        self.notebook.add(self.aba_correlacao, text="5. Correlação")
        self.notebook.add(self.aba_preparacao, text="6. Preparação")
        self.notebook.add(self.aba_treinamento, text="7. Treinamento")
        self.notebook.add(self.aba_coeficientes, text="8. Coeficientes")
        self.notebook.add(self.aba_metricas, text="9. Métricas")
        self.notebook.add(self.aba_previsao, text="10. Previsão Individual")
        self.notebook.add(self.aba_graficos, text="11. Gráficos")
        self.notebook.add(self.aba_ajuda, text="12. Ajuda & Teoria")

        # Constrói o conteúdo de cada aba
        self._setup_aba_visao_geral()
        self._setup_aba_geracao()
        self._setup_aba_tabela()
        self._setup_aba_estatistica()
        self._setup_aba_correlacao()
        self._setup_aba_preparacao()
        self._setup_aba_treinamento()
        self._setup_aba_coeficientes()
        self._setup_aba_metricas()
        self._setup_aba_previsao()
        self._setup_aba_graficos()
        self._setup_aba_ajuda()

    # ============================================================
    # ABA 1 — VISÃO GERAL
    # ============================================================
    def _setup_aba_visao_geral(self):
        panel = ttk.Frame(self.aba_visao_geral, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        lbl = ttk.Label(panel, text="Bem-vindo ao MVP de Análise Preditiva para Seguros", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=10)

        txt_info = tk.Text(panel, bg=Cores.PANEL_BG, fg=Cores.TEXT_MAIN, font=Fontes.CORPO, relief="flat", wrap="word")
        txt_info.pack(fill=tk.BOTH, expand=True, pady=10)

        conteudo = (
            f"{ConfiguracaoSistema.AVISO_EDUCACIONAL}\n\n"
            "OBJETIVO DO SISTEMA:\n"
            "Demonstrar didaticamente o pipeline completo de Ciência de Dados e Aprendizado de Máquina "
            "com Regressão Linear Múltipla, implementando TODA a matemática manualmente via NumPy e Álgebra Linear, "
            "sem utilizar bibliotecas como Scikit-Learn ou TensorFlow.\n\n"
            "FLUXO DE TRABALHO RECOMENDADO:\n"
            "1. Aba 'Gerar Base': Crie uma base sintética coerente com regras de seguros.\n"
            "2. Abas 'Estatística' & 'Correlação': Explore a distribuição e as relações entre as variáveis.\n"
            "3. Aba 'Preparação': Divida os dados em Treino/Teste e aplique Normalização Z-score sem data leakage.\n"
            "4. Aba 'Treinamento': Treine o modelo ajustando a Equação Normal (pseudoinversa β = pinv(XᵀX)Xᵀy).\n"
            "5. Aba 'Previsão Individual': Informe os dados de um cliente e simule estimativas de propensão, permanência e risco.\n"
            "6. Aba 'Gráficos': Visualize diagnósticos de resíduos e aderência do modelo.\n"
        )
        txt_info.insert("1.0", conteudo)
        txt_info.configure(state="disabled")

    # ============================================================
    # ABA 2 — GERAÇÃO DA BASE
    # ============================================================
    def _setup_aba_geracao(self):
        panel = ttk.Frame(self.aba_geracao, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        lbl_t = ttk.Label(panel, text="Parâmetros para Geração da Base Sintética", style="Subtitulo.TLabel")
        lbl_t.pack(anchor="w", pady=10)

        f_inputs = ttk.Frame(panel, style="Panel.TFrame")
        f_inputs.pack(anchor="w", pady=10)

        ttk.Label(f_inputs, text="Quantidade de Clientes (10 - 10.000):", style="Panel.TLabel").grid(row=0, column=0, padx=5, pady=5, sticky="w")
        self.ent_qtd = ttk.Entry(f_inputs, width=15)
        self.ent_qtd.insert(0, str(ParametrosModelo.QTD_CLIENTES_PADRAO))
        self.ent_qtd.grid(row=0, column=1, padx=5, pady=5)

        ttk.Label(f_inputs, text="Semente de Aleatoriedade (Seed):", style="Panel.TLabel").grid(row=1, column=0, padx=5, pady=5, sticky="w")
        self.ent_semente = ttk.Entry(f_inputs, width=15)
        self.ent_semente.insert(0, str(ParametrosModelo.SEMENTE_PADRAO))
        self.ent_semente.grid(row=1, column=1, padx=5, pady=5)

        btn_gerar = ttk.Button(panel, text="⚡ Gerar Nova Base Sintética", style="Primary.TButton", command=self._acao_gerar_base)
        btn_gerar.pack(anchor="w", pady=15)

        self.lbl_status_geracao = ttk.Label(panel, text="", style="Panel.TLabel", foreground=Cores.ACCENT_SECONDARY)
        self.lbl_status_geracao.pack(anchor="w", pady=5)

    def _acao_gerar_base(self):
        qtd_str = self.ent_qtd.get()
        sem_str = self.ent_semente.get()

        ok, params, msg_erro = validar_parametros_geracao(qtd_str, sem_str)
        if not ok:
            messagebox.showerror("Erro de Validação", msg_erro, parent=self)
            return

        try:
            gerador = GeradorBaseSintetica(semente=params["semente"])
            self.df_base = gerador.gerar(quantidade=params["quantidade"])
            
            # Recalcula estatísticas e reseta modelo
            self.analisador_estatistico = AnalisadorEstatistico(self.df_base)
            self.analisador_correlacao = AnalisadorCorrelacao(self.df_base)
            self.preparador = None
            self.dados_preparados = None
            self.modelos_treinados.clear()
            self.gerador_previsao = None

            self._atualizar_todas_as_visoes()
            self.lbl_status_geracao.config(text=f"✅ Base sintética com {len(self.df_base)} clientes gerada com sucesso!")
            messagebox.showinfo("Sucesso", f"Base sintética com {len(self.df_base)} registros criada com sucesso!", parent=self)
        except Exception as e:
            messagebox.showerror("Erro na Geração", f"Ocorreu um erro ao gerar a base: {e}", parent=self)

    def _gerar_base_inicial(self):
        """Gera automaticamente a base inicial padrão na inicialização do app."""
        gerador = GeradorBaseSintetica(semente=ParametrosModelo.SEMENTE_PADRAO)
        self.df_base = gerador.gerar(quantidade=ParametrosModelo.QTD_CLIENTES_PADRAO)
        self.analisador_estatistico = AnalisadorEstatistico(self.df_base)
        self.analisador_correlacao = AnalisadorCorrelacao(self.df_base)
        self._atualizar_todas_as_visoes()

    # ============================================================
    # ABA 3 — TABELA DE DADOS
    # ============================================================
    def _setup_aba_tabela(self):
        panel = ttk.Frame(self.aba_tabela, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        lbl = ttk.Label(panel, text="Visualização de Registros da Base Sintética", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=5)

        self.tree_dados = ttk.Treeview(panel, show="headings")
        self.tree_dados.pack(fill=tk.BOTH, expand=True, pady=5)

        scrollbar_y = ttk.Scrollbar(self.tree_dados, orient="vertical", command=self.tree_dados.yview)
        self.tree_dados.configure(yscrollcommand=scrollbar_y.set)
        scrollbar_y.pack(side=tk.RIGHT, fill=tk.Y)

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
    # ABA 4 — ESTATÍSTICA DESCRITIVA
    # ============================================================
    def _setup_aba_estatistica(self):
        panel = ttk.Frame(self.aba_estatistica, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        lbl = ttk.Label(panel, text="Estatísticas Descritivas Calculadas Manualmente", style="Subtitulo.TLabel")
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
    # ABA 5 — CORRELAÇÃO DE PEARSON
    # ============================================================
    def _setup_aba_correlacao(self):
        panel = ttk.Frame(self.aba_correlacao, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        lbl = ttk.Label(panel, text="Pares de Variáveis Mais Correlacionados (Pearson)", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=5)

        self.tree_corr = ttk.Treeview(panel, show="headings")
        self.tree_corr.pack(fill=tk.BOTH, expand=True, pady=5)

    def _renderizar_correlacao(self):
        if self.analisador_correlacao is None:
            return
        pares = self.analisador_correlacao.pares_mais_correlacionados(n=15)
        
        self.tree_corr.delete(*self.tree_corr.get_children())
        cols = ["var1", "var2", "r", "interpretacao"]
        self.tree_corr["columns"] = cols

        self.tree_corr.heading("var1", text="Variável 1")
        self.tree_corr.heading("var2", text="Variável 2")
        self.tree_corr.heading("r", text="Coeficiente (r)")
        self.tree_corr.heading("interpretacao", text="Interpretação")

        for p in pares:
            self.tree_corr.insert("", "end", values=[p["var1"], p["var2"], f"{p['r']:.4f}", p["interpretacao"]])

    # ============================================================
    # ABA 6 — PREPARAÇÃO E NORMALIZAÇÃO
    # ============================================================
    def _setup_aba_preparacao(self):
        panel = ttk.Frame(self.aba_preparacao, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        lbl = ttk.Label(panel, text="Divisão Treino/Teste e Normalização Z-Score", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=5)

        btn_prep = ttk.Button(panel, text="⚙️ Processar Preparação dos Dados (80% Treino / 20% Teste)", style="Primary.TButton", command=self._acao_preparar_dados)
        btn_prep.pack(anchor="w", pady=10)

        self.lbl_info_prep = ttk.Label(panel, text="Status: Dados ainda não preparados.", style="Panel.TLabel")
        self.lbl_info_prep.pack(anchor="w", pady=5)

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

            self.lbl_info_prep.config(text=f"✅ Dados preparados: {self.dados_preparados['n_treino']} Treino / {self.dados_preparados['n_teste']} Teste. Proteção Anti-Leakage Ativa!")

            self.txt_prep_details.config(state="normal")
            self.txt_prep_details.delete("1.0", tk.END)

            resumo_text = f"=== ESTATÍSTICAS DE NORMALIZAÇÃO (CALCULADAS APENAS NO TREINO) ===\n\n"
            for col, media, desvio in zip(params_norm["colunas"], params_norm["medias"], params_norm["desvios"]):
                resumo_text += f" • {col:28s} -> Média Treino: {media:10.4f} | Desvio Treino: {desvio:10.4f}\n"

            resumo_text += f"\n✓ Formato X_treino: {self.dados_preparados['X_treino'].shape}\n"
            resumo_text += f"✓ Formato X_teste : {self.dados_preparados['X_teste'].shape}\n"

            self.txt_prep_details.insert("1.0", resumo_text)
            self.txt_prep_details.config(state="disabled")

            messagebox.showinfo("Sucesso", "Dados preparados e normalizados com sucesso (Sem Data Leakage)!", parent=self)
        except Exception as e:
            messagebox.showerror("Erro na Preparação", f"Falha ao preparar dados: {e}", parent=self)

    # ============================================================
    # ABA 7 — TREINAMENTO DO MODELO
    # ============================================================
    def _setup_aba_treinamento(self):
        panel = ttk.Frame(self.aba_treinamento, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        lbl = ttk.Label(panel, text="Treinamento Manual da Regressão Linear Múltipla", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=5)

        f_alvo = ttk.Frame(panel, style="Panel.TFrame")
        f_alvo.pack(anchor="w", pady=10)

        ttk.Label(f_alvo, text="Selecione a Variável-Alvo:", style="Panel.TLabel").pack(side=tk.LEFT, padx=5)
        self.combo_alvo = ttk.Combobox(f_alvo, values=ParametrosModelo.COLUNAS_ALVO, state="readonly", width=25)
        self.combo_alvo.set(self.alvo_atual)
        self.combo_alvo.pack(side=tk.LEFT, padx=5)
        self.combo_alvo.bind("<<ComboboxSelected>>", self._on_trocar_alvo)

        btn_treinar = ttk.Button(panel, text="🧠 Treinar Modelo (Equação Normal β = pinv(XᵀX)Xᵀy)", style="Success.TButton", command=self._acao_treinar_modelo)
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
            self.lbl_status_treino.config(text=f"✅ Modelo para '{self.alvo_atual}' treinado com sucesso via Equação Normal!")
            messagebox.showinfo("Sucesso", f"Modelo de Regressão Linear para '{self.alvo_atual}' treinado!", parent=self)
        except Exception as e:
            messagebox.showerror("Erro no Treinamento", f"Falha ao treinar modelo: {e}", parent=self)

    # ============================================================
    # ABA 8 — COEFICIENTES E EQUAÇÃO
    # ============================================================
    def _setup_aba_coeficientes(self):
        panel = ttk.Frame(self.aba_coeficientes, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        lbl = ttk.Label(panel, text="Equação Linear Ajustada e Pesos (β)", style="Subtitulo.TLabel")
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
    # ABA 9 — MÉTRICAS DE DESEMPENHO
    # ============================================================
    def _setup_aba_metricas(self):
        panel = ttk.Frame(self.aba_metricas, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        lbl = ttk.Label(panel, text="Métricas de Avaliação de Desempenho (Treino vs Teste)", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=5)

        self.txt_metricas = tk.Text(panel, bg=Cores.PANEL_BG, fg=Cores.TEXT_MAIN, font=Fontes.MONOSPACED, relief="flat")
        self.txt_metricas.pack(fill=tk.BOTH, expand=True, pady=10)

    def _renderizar_metricas(self):
        if self.alvo_atual not in self.modelos_treinados or self.dados_preparados is None:
            self.txt_metricas.config(state="normal")
            self.txt_metricas.delete("1.0", tk.END)
            self.txt_metricas.insert("1.0", "Treine o modelo na Aba 7 para visualizar as métricas de desempenho.")
            self.txt_metricas.config(state="disabled")
            return

        modelo = self.modelos_treinados[self.alvo_atual]
        y_prev_treino = modelo.prever(self.dados_preparados["X_treino"])
        y_prev_teste = modelo.prever(self.dados_preparados["X_teste"])

        m_tr = modelo.calcular_metricas(self.dados_preparados["y_treino"], y_prev_treino)
        m_te = modelo.calcular_metricas(self.dados_preparados["y_teste"], y_prev_teste)

        texto = (
            f"=== MÉTRICAS DO MODELO: {self.alvo_atual.upper()} ===\n\n"
            f"📊 CONJUNTO DE TREINO (N = {m_tr['n']}):\n"
            f"   • Coeficiente de Determinação (R²): {m_tr['r2']:.4f}\n"
            f"   • Erro Absoluto Médio (MAE)       : {m_tr['mae']:.4f}\n"
            f"   • Erro Quadrático Médio (MSE)     : {m_tr['mse']:.4f}\n"
            f"   • Raiz do Erro Quadrático (RMSE)  : {m_tr['rmse']:.4f}\n\n"
            f"🧪 CONJUNTO DE TESTE (N = {m_te['n']}) [AVALIAÇÃO DE GENERALIZAÇÃO]:\n"
            f"   • Coeficiente de Determinação (R²): {m_te['r2']:.4f}\n"
            f"   • Erro Absoluto Médio (MAE)       : {m_te['mae']:.4f}\n"
            f"   • Erro Quadrático Médio (MSE)     : {m_te['mse']:.4f}\n"
            f"   • Raiz do Erro Quadrático (RMSE)  : {m_te['rmse']:.4f}\n"
        )

        self.txt_metricas.config(state="normal")
        self.txt_metricas.delete("1.0", tk.END)
        self.txt_metricas.insert("1.0", texto)
        self.txt_metricas.config(state="disabled")

    # ============================================================
    # ABA 10 — PREVISÃO INDIVIDUAL
    # ============================================================
    def _setup_aba_previsao(self):
        panel = ttk.Frame(self.aba_previsao, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        lbl = ttk.Label(panel, text="Simulação de Previsão para Novo Cliente Individual", style="Subtitulo.TLabel")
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
            messagebox.showerror("Erro na Previsão", f"Falha ao gerar previsão: {e}", parent=self)

    # ============================================================
    # ABA 11 — GRÁFICOS & VISUALIZAÇÕES
    # ============================================================
    def _setup_aba_graficos(self):
        panel = ttk.Frame(self.aba_graficos, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        lbl = ttk.Label(panel, text="Visualizações Gráficas e Diagnósticos do Modelo", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=5)

        self.f_chart_container = ttk.Frame(panel, style="Panel.TFrame")
        self.f_chart_container.pack(fill=tk.BOTH, expand=True, pady=5)

    def _renderizar_graficos(self):
        # Limpa widgets anteriores
        for w in self.f_chart_container.winfo_children():
            w.destroy()

        if self.df_base is None:
            return

        if self.alvo_atual in self.modelos_treinados and self.dados_preparados is not None:
            modelo = self.modelos_treinados[self.alvo_atual]
            y_real = self.dados_preparados["y_teste"]
            y_prev = modelo.prever(self.dados_preparados["X_teste"])
            residuos = y_real - y_prev

            fig = gerar_grafico_real_vs_predito(y_real, y_prev, self.alvo_atual)
        else:
            fig = gerar_grafico_distribuicao(self.df_base, "idade")

        canvas = FigureCanvasTkAgg(fig, master=self.f_chart_container)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ============================================================
    # ABA 12 — AJUDA & CONCEITOS TEÓRICOS
    # ============================================================
    def _setup_aba_ajuda(self):
        panel = ttk.Frame(self.aba_ajuda, style="Panel.TFrame")
        panel.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        lbl = ttk.Label(panel, text="Fundamentação Teórica e Conceitos Estatísticos", style="Subtitulo.TLabel")
        lbl.pack(anchor="w", pady=5)

        txt_ajuda = tk.Text(panel, bg=Cores.PANEL_BG, fg=Cores.TEXT_MAIN, font=Fontes.CORPO, relief="flat", wrap="word")
        txt_ajuda.pack(fill=tk.BOTH, expand=True, pady=10)

        conteudo = (
            "EQUAÇÃO NORMAL DE MÍNIMOS QUADRADOS:\n"
            "A Regressão Linear Múltipla busca encontrar o vetor de parâmetros β que minimiza a soma dos erros quadráticos. "
            "A solução analítica exata é dada por:\n"
            "   β = (XᵀX)⁻¹ Xᵀ y\n\n"
            "PSEUDOINVERSA DE MOORE-PENROSE:\n"
            "Para evitar falhas numéricas quando a matriz XᵀX é singular ou mal-condicionada (multicolinearidade), "
            "utilizamos a Pseudoinversa np.linalg.pinv(X), que generaliza a inversão e fornece a solução de menor norma.\n\n"
            "PREVENÇÃO DE DATA LEAKAGE:\n"
            "A normalização Z-score padroniza os dados com Média=0 e Desvio=1. Para evitar que informações do teste vazem para o treino, "
            "as médias e desvios-padrão são calculados EXCLUSIVAMENTE sobre o conjunto de treino e reutilizados no conjunto de teste e em novos clientes.\n"
        )
        txt_ajuda.insert("1.0", conteudo)
        txt_ajuda.configure(state="disabled")

    # ============================================================
    # ATUALIZAÇÃO GERAL DE VISÕES
    # ============================================================
    def _atualizar_todas_as_visoes(self):
        self._renderizar_tabela_dados()
        self._renderizar_estatisticas()
        self._renderizar_correlacao()
        self._atualizar_visoes_modelo()

    def _atualizar_visoes_modelo(self):
        self._renderizar_coeficientes()
        self._renderizar_metricas()
        self._renderizar_graficos()


if __name__ == "__main__":
    app = AplicacaoMVP()
    app.mainloop()
