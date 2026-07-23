"""
interface.py — Interface Gráfica Principal com Tkinter
======================================================
Módulo responsável pela construção e controle completo da
interface gráfica da aplicação usando Tkinter e ttk.

Responsabilidade única: apresentar e controlar a interação do
usuário, delegando toda a lógica de negócio e matemática
para os módulos especializados (modelo.py, predicao.py, etc.).

Classes principais:
    AplicacaoPrincipal: Janela root e sistema de navegação principal.
    AbaVisaoGeral: Aba 1 — Objetivo e conceitos do MVP.
    AbaBaseSintetica: Aba 2 — Geração e visualização da base.
    AbaEstatisticas: Aba 3 — Cards com estatísticas descritivas.
    AbaAnaliseExploradora: Aba 4 — Gráficos exploratórios.
    AbaCorrelacao: Aba 5 — Mapa de calor e análise de correlação.
    AbaPreparacaoDados: Aba 6 — Codificação e normalização.
    AbaTreinamento: Aba 7 — Treinamento dos modelos.
    AbaAvaliacao: Aba 8 — Métricas e gráficos de avaliação.
    AbaCoeficientes: Aba 9 — Visualização dos coeficientes.
    AbaAnaliseCliente: Aba 10 — Formulário e análise individual.
    AbaConsole: Aba 11 — Log interno do sistema.
    AbaExportacoes: Aba 12 — Exportação de dados e relatórios.

Uso:
    from interface import AplicacaoPrincipal
    app = AplicacaoPrincipal()
    app.iniciar()
"""

# ============================================================
# Implementação será realizada na Etapa 6.
# ============================================================
