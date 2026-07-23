"""
visualizacoes.py — Gráficos Integrados ao Tkinter
==================================================
Módulo responsável pela criação e exibição de todos os gráficos
da aplicação, utilizando Matplotlib integrado ao canvas do Tkinter.

Responsabilidade única: gerar visualizações de dados (histogramas,
dispersões, boxplots, mapas de calor, barras) e integrá-las
aos frames da interface, sem uso do Seaborn ou similar.

Classe principal:
    GeradorGraficos: Cria, renderiza e salva todos os gráficos
        da aplicação. Gerencia o ciclo de vida das figuras
        para evitar vazamentos de memória (plt.close()).

Gráficos implementados:
    - Histograma de idade e renda
    - Barras por estado civil e histórico de crédito
    - Dispersão (idade × propensão, seguros × permanência etc.)
    - Boxplot das pontuações
    - Mapa de calor da correlação (construído com matplotlib puro)
    - Gráfico real × previsto
    - Gráfico de resíduos e histograma dos resíduos
    - Gráfico de coeficientes

Uso:
    from visualizacoes import GeradorGraficos
    gerador = GeradorGraficos(frame_tkinter)
    gerador.histograma_idade(dataframe)
"""

# ============================================================
# Implementação será realizada na Etapa 6 (Interface).
# ============================================================
