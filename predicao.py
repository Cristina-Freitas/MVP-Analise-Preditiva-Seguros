"""
predicao.py — Preparação de Dados e Geração de Previsões
=========================================================
Módulo responsável pela preparação dos dados para o modelo e
pela geração de previsões para novos clientes individuais.

Responsabilidade única: transformar dados brutos em formato adequado
para o modelo (codificação, divisão, normalização) e aplicar
o modelo treinado a novos registros.

Classes principais:
    PreparadorDados: Codifica variáveis categóricas manualmente,
        divide treino/teste e normaliza sem vazamento de dados.
    GeradorPrevisao: Aplica os mapeamentos e o modelo treinado
        a um novo cliente informado pelo usuário.

Regras de ouro implementadas:
    - Normalização calculada APENAS no conjunto de treino
    - Mesmos mapeamentos aplicados a dados novos
    - Sem uso de OneHotEncoder, LabelEncoder ou train_test_split

Uso:
    from predicao import PreparadorDados, GeradorPrevisao
    preparador = PreparadorDados()
    X_treino, X_teste, y_treino, y_teste = preparador.preparar(df, alvo='propensao')
"""

# ============================================================
# Implementação será realizada na Etapa 4 (PreparadorDados)
# e na Etapa 5/6 (GeradorPrevisao).
# ============================================================
