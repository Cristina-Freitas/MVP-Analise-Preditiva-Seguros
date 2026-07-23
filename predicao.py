# -*- coding: utf-8 -*-
"""
predicao.py — Preparação de Dados para o Modelo
=================================================
Módulo responsável por transformar o DataFrame bruto gerado pelo
gerador_base.py em matrizes numéricas prontas para o modelo de
regressão linear múltipla.

REGRA DO PROJETO: Sem sklearn, LabelEncoder, OneHotEncoder
ou train_test_split. Toda a preparação é manual usando numpy e pandas.

Responsabilidade única:
    - Selecionar as variáveis preditoras corretas.
    - Codificar variáveis categóricas ordinais manualmente.
    - Dividir os dados em conjuntos de treino e teste de forma reprodutível.
    - Normalizar (Z-score) usando APENAS os parâmetros do conjunto de treino,
      evitando vazamento de dados (data leakage) para o conjunto de teste.
    - Armazenar e expor os parâmetros de normalização para uso futuro.

O que é vazamento de dados (data leakage)?
    Ocorre quando informações do conjunto de teste "vazam" para o
    treinamento do modelo, inflando artificialmente as métricas.
    Exemplo clássico: calcular a média para normalização usando
    todos os dados (treino + teste). Isso faz o modelo "ver" o
    futuro e produzir métricas irrealisticamente boas.
    Solução: calcular média e desvio-padrão APENAS no treino e
    aplicar esses mesmos valores ao teste.

Classes implementadas nesta etapa:
    PreparadorDados: Realiza toda a preparação descrita acima.
        Produz arrays numpy prontos para o modelo de regressão.

Nota — GeradorPrevisao (Etapa 5):
    A classe responsável por aplicar o modelo treinado a novos
    clientes individuais será implementada na Etapa 5, após o
    modelo de regressão estar disponível em modelo.py.

Uso:
    from predicao import PreparadorDados

    preparador = PreparadorDados()
    resultado = preparador.preparar(df, alvo="propensao_contratacao")

    X_treino = resultado["X_treino"]
    X_teste  = resultado["X_teste"]
    y_treino = resultado["y_treino"]
    y_teste  = resultado["y_teste"]
    params   = resultado["params_normalizacao"]
"""

from typing import Any

import numpy as np
import pandas as pd

from utils import embaralhar_indices


# ============================================================
# Constantes de configuração da preparação
# ============================================================

# Variáveis preditoras que o modelo usará como entradas.
# Estas são as colunas numéricas (ou já codificadas como ordinais)
# que representam características observáveis de cada cliente.
# Variáveis categóricas puras (como faixa_renda textual, estado_civil)
# são excluídas aqui pois já possuem equivalentes numéricos/ordinais
# (renda_codigo, credito_score) que serão usados diretamente.
COLUNAS_PREDITORAS: list[str] = [
    "idade",
    "renda_codigo",           # Ordinal 1-5 (substitui faixa_renda textual)
    "tempo_emprego",
    "possui_imovel",          # Binário 0/1
    "possui_veiculo",         # Binário 0/1
    "credito_score",          # Ordinal 1-4 (substitui historico_credito textual)
    "quantidade_filhos",
    "possui_seguro",          # Binário 0/1
    "quantidade_seguros_ativos",
]

# Variáveis-alvo disponíveis para treinamento do modelo.
# Cada modelo de regressão é treinado para prever apenas UM alvo por vez.
COLUNAS_ALVO_VALIDAS: list[str] = [
    "propensao_contratacao",
    "permanencia_estimada",
    "risco_churn",
]

# Proporção padrão de dados reservados para teste.
# 80% treino / 20% teste é uma divisão clássica em ML supervisionado.
PROPORCAO_TESTE_PADRAO: float = 0.20

# Valor mínimo de amostras para o conjunto de treino.
# Abaixo disso, a regressão pode não convergir adequadamente.
MIN_AMOSTRAS_TREINO: int = 10


# ============================================================
# Classe principal — PreparadorDados
# ============================================================

class PreparadorDados:
    """
    Prepara os dados brutos do DataFrame para treinamento da regressão linear.

    Pipeline de transformação executado por preparar():
        1. Validação das entradas (DataFrame, alvo, colunas)
        2. Extração das colunas preditoras e do alvo como arrays numpy
        3. Embaralhamento reprodutível dos índices (evita viés de ordem)
        4. Divisão treino/teste pela proporção configurada
        5. Normalização Z-score calculada APENAS no treino, aplicada ao teste
        6. Retorno de todos os arrays e parâmetros em um dicionário

    Atributos:
        proporcao_teste (float): Fração dos dados reservada para teste.
        semente (int): Semente para reprodutibilidade do embaralhamento.
        _resultado (dict | None): Cache do último resultado de preparar().

    Exemplo completo:
        from predicao import PreparadorDados
        from gerador_base import GeradorBaseSintetica

        df = GeradorBaseSintetica(42).gerar(200)
        prep = PreparadorDados()
        res = prep.preparar(df, alvo="propensao_contratacao")

        print(f"Treino: {res['X_treino'].shape}")   # (160, 9)
        print(f"Teste:  {res['X_teste'].shape}")    # (40, 9)
    """

    def __init__(
        self,
        proporcao_teste: float = PROPORCAO_TESTE_PADRAO,
        semente: int = 42,
    ) -> None:
        """
        Inicializa o preparador com as configurações de divisão.

        Parâmetros:
            proporcao_teste (float): Fração dos dados usada como teste.
                Deve estar no intervalo (0.05, 0.50). Padrão: 0.20.
            semente (int): Semente para o embaralhamento reprodutível.
                Deve ser o mesmo valor usado no gerador para consistência.

        Exceções:
            ValueError: Se proporcao_teste estiver fora de (0.05, 0.50).
        """
        if not (0.05 < proporcao_teste < 0.50):
            raise ValueError(
                f"proporcao_teste deve estar entre 0.05 e 0.50 (exclusive). "
                f"Recebido: {proporcao_teste}"
            )

        self.proporcao_teste: float = proporcao_teste
        self.semente: int = semente
        self._resultado: dict[str, Any] | None = None

    # ----------------------------------------------------------
    # Métodos públicos
    # ----------------------------------------------------------

    def preparar(
        self,
        df: pd.DataFrame,
        alvo: str,
        colunas_preditoras: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Executa o pipeline completo de preparação dos dados.

        Parâmetros:
            df (pd.DataFrame): DataFrame gerado por GeradorBaseSintetica.
            alvo (str): Nome da variável-alvo a prever.
                Deve ser uma das COLUNAS_ALVO_VALIDAS.
            colunas_preditoras (list[str] | None): Colunas preditoras
                a usar. Se None, usa COLUNAS_PREDITORAS padrão.

        Retorno:
            dict com as seguintes chaves:
                "X_treino"         : np.ndarray shape (n_treino, n_features) — normalizado
                "X_teste"          : np.ndarray shape (n_teste,  n_features) — normalizado
                "y_treino"         : np.ndarray shape (n_treino,) — escala original
                "y_teste"          : np.ndarray shape (n_teste,)  — escala original
                "X_treino_bruto"   : np.ndarray shape (n_treino, n_features) — sem normalização
                "X_teste_bruto"    : np.ndarray shape (n_teste,  n_features) — sem normalização
                "colunas_preditoras": list[str] — nomes das colunas usadas
                "alvo"             : str — nome da variável-alvo
                "params_normalizacao": dict com "medias" e "desvios" (arrays)
                "n_treino"         : int — quantidade de amostras no treino
                "n_teste"          : int — quantidade de amostras no teste
                "indices_treino"   : list[int] — índices originais do DataFrame
                "indices_teste"    : list[int] — índices originais do DataFrame

        Exceções:
            ValueError: Se o DataFrame estiver vazio ou tiver poucos dados.
            ValueError: Se o alvo não for uma das variáveis-alvo válidas.
            ValueError: Se alguma coluna preditora não existir no DataFrame.
        """
        if colunas_preditoras is None:
            colunas_preditoras = COLUNAS_PREDITORAS

        # Valida entradas antes de qualquer transformação
        self._validar_entradas(df, alvo, colunas_preditoras)

        # Extrai os arrays brutos (sem transformação ainda)
        X_bruto = df[colunas_preditoras].to_numpy(dtype=float)
        y = df[alvo].to_numpy(dtype=float)
        n_total = len(y)

        # Embaralha para evitar viés de ordem nos dados gerados sequencialmente.
        # Um modelo treinado apenas nos primeiros 80% dos dados gerados poderia
        # capturar padrões de geração em vez de padrões reais.
        indices_embaralhados = embaralhar_indices(n_total, semente=self.semente)

        # Divide os índices em treino e teste pela proporção configurada
        n_teste = max(1, round(n_total * self.proporcao_teste))
        n_treino = n_total - n_teste

        if n_treino < MIN_AMOSTRAS_TREINO:
            raise ValueError(
                f"Conjunto de treino muito pequeno: {n_treino} amostras. "
                f"Aumente o total de dados ou reduza proporcao_teste."
            )

        # Os primeiros n_teste índices embaralhados formam o conjunto de teste.
        # Isso é equivalente ao train_test_split com shuffle=True.
        indices_teste = indices_embaralhados[:n_teste]
        indices_treino = indices_embaralhados[n_teste:]

        X_treino_bruto = X_bruto[indices_treino]
        X_teste_bruto = X_bruto[indices_teste]
        y_treino = y[indices_treino]
        y_teste = y[indices_teste]

        # NORMALIZAÇÃO Z-SCORE — sem vazamento de dados:
        # Parâmetros (média e desvio) calculados SOMENTE no treino.
        # Os mesmos parâmetros são aplicados ao teste para simular
        # o que acontece na produção (dados novos não têm acesso ao histórico).
        medias_treino, desvios_treino = self._calcular_params_normalizacao(X_treino_bruto)
        X_treino = self._normalizar(X_treino_bruto, medias_treino, desvios_treino)
        X_teste = self._normalizar(X_teste_bruto, medias_treino, desvios_treino)

        self._resultado = {
            "X_treino": X_treino,
            "X_teste": X_teste,
            "y_treino": y_treino,
            "y_teste": y_teste,
            "X_treino_bruto": X_treino_bruto,
            "X_teste_bruto": X_teste_bruto,
            "colunas_preditoras": list(colunas_preditoras),
            "alvo": alvo,
            "params_normalizacao": {
                "medias": medias_treino,
                "desvios": desvios_treino,
                "colunas": list(colunas_preditoras),
            },
            "n_treino": n_treino,
            "n_teste": n_teste,
            "indices_treino": indices_treino,
            "indices_teste": indices_teste,
        }

        return self._resultado

    def obter_resultado(self) -> dict[str, Any]:
        """
        Retorna o resultado do último preparar() chamado.

        Retorno:
            dict: Resultado armazenado em cache.

        Exceções:
            ValueError: Se preparar() ainda não foi chamado.
        """
        if self._resultado is None:
            raise ValueError(
                "Nenhuma preparação foi realizada. Execute preparar() primeiro."
            )
        return self._resultado

    def normalizar_novo_registro(
        self,
        registro: dict[str, float],
        colunas_preditoras: list[str] | None = None,
    ) -> np.ndarray:
        """
        Normaliza um único registro novo usando os parâmetros do treino.

        Aplica os mesmos parâmetros (médias e desvios do treino) a um
        registro individual para que ele possa ser usado como entrada
        do modelo treinado.

        Parâmetros:
            registro (dict[str, float]): Valores das variáveis preditoras
                do novo cliente, com as mesmas chaves usadas no treino.
            colunas_preditoras (list[str] | None): Ordem das colunas.
                Se None, usa a ordem armazenada no resultado.

        Retorno:
            np.ndarray: Array 1D normalizado, shape (n_features,).

        Exceções:
            ValueError: Se preparar() não foi chamado antes.
            ValueError: Se alguma chave obrigatória estiver ausente.
        """
        resultado = self.obter_resultado()

        if colunas_preditoras is None:
            colunas_preditoras = resultado["colunas_preditoras"]

        # Verifica se todas as colunas necessárias estão no registro
        ausentes = [c for c in colunas_preditoras if c not in registro]
        if ausentes:
            raise ValueError(
                f"Colunas ausentes no registro: {ausentes}. "
                f"Esperado: {colunas_preditoras}"
            )

        # Extrai os valores na ordem correta das colunas
        valores = np.array([registro[c] for c in colunas_preditoras], dtype=float)
        params = resultado["params_normalizacao"]
        return self._normalizar(valores.reshape(1, -1), params["medias"], params["desvios"])[0]

    # ----------------------------------------------------------
    # Métodos privados — validação e transformações
    # ----------------------------------------------------------

    def _validar_entradas(
        self,
        df: pd.DataFrame,
        alvo: str,
        colunas_preditoras: list[str],
    ) -> None:
        """
        Valida o DataFrame, o alvo e as colunas preditoras antes da preparação.

        Exceções:
            ValueError: Para qualquer combinação de entradas inválidas.
        """
        if df.empty:
            raise ValueError("O DataFrame está vazio.")

        n_minimo = round(1 / self.proporcao_teste) + MIN_AMOSTRAS_TREINO
        if len(df) < n_minimo:
            raise ValueError(
                f"DataFrame tem {len(df)} registros. Mínimo necessário: {n_minimo}."
            )

        if alvo not in COLUNAS_ALVO_VALIDAS:
            raise ValueError(
                f"Alvo '{alvo}' inválido. Alvos permitidos: {COLUNAS_ALVO_VALIDAS}"
            )

        if alvo not in df.columns:
            raise ValueError(
                f"Coluna-alvo '{alvo}' não encontrada no DataFrame."
            )

        colunas_ausentes = [c for c in colunas_preditoras if c not in df.columns]
        if colunas_ausentes:
            raise ValueError(
                f"Colunas preditoras ausentes no DataFrame: {colunas_ausentes}"
            )

        # Verifica se há valores nulos nas colunas que serão usadas
        colunas_usar = colunas_preditoras + [alvo]
        nulos = df[colunas_usar].isnull().sum()
        colunas_com_nulos = nulos[nulos > 0]
        if not colunas_com_nulos.empty:
            raise ValueError(
                f"Colunas com valores nulos: {colunas_com_nulos.to_dict()}. "
                f"Trate os nulos antes de preparar os dados."
            )

    def _calcular_params_normalizacao(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calcula média e desvio-padrão de cada coluna do array de treino.

        Usa ddof=0 (divisor n) para a normalização, pois o objetivo é
        padronizar a escala das variáveis, não estimar a variância
        populacional. Isso é consistente com a convenção do sklearn.StandardScaler.

        Para colunas com desvio-padrão zero (variável constante), substitui
        por 1.0 para evitar divisão por zero. Isso efetivamente mantém
        a variável em sua escala original (sem normalização), o que é
        matematicamente correto: se não há variação, não há o que normalizar.

        Parâmetros:
            X (np.ndarray): Matriz de features do treino, shape (n, p).

        Retorno:
            tuple: (medias, desvios), ambos arrays 1D shape (p,).
        """
        medias = np.mean(X, axis=0)
        desvios = np.std(X, axis=0, ddof=0)

        # Substitui desvios zero por 1.0 para evitar divisão por zero.
        # Colunas com desvio zero são constantes (sem variação informativa).
        desvios = np.where(desvios < 1e-10, 1.0, desvios)

        return medias, desvios

    def _normalizar(
        self,
        X: np.ndarray,
        medias: np.ndarray,
        desvios: np.ndarray,
    ) -> np.ndarray:
        """
        Aplica a padronização Z-score ao array X usando parâmetros externos.

        Fórmula: Z = (X - μ) / σ

        Onde μ e σ são, OBRIGATORIAMENTE, os parâmetros do conjunto de TREINO.
        Nunca recalcule μ e σ usando o conjunto de teste — isso seria
        data leakage.

        O resultado Z terá (aproximadamente) média 0 e desvio-padrão 1
        no conjunto de treino. No conjunto de teste, as médias e desvios
        serão ligeiramente diferentes de 0 e 1 respectivamente, o que
        é esperado e desejado — reflete a distribuição real dos dados.

        Parâmetros:
            X (np.ndarray): Matriz a normalizar, shape (n, p) ou (1, p).
            medias (np.ndarray): Médias do treino, shape (p,).
            desvios (np.ndarray): Desvios-padrão do treino, shape (p,).

        Retorno:
            np.ndarray: Matriz normalizada com mesmo shape de X.
        """
        return (X - medias) / desvios


# ============================================================
# Classe 2 — GeradorPrevisao (Etapa 5)
# ============================================================

class GeradorPrevisao:
    """
    Aplica o modelo de regressão treinado a um novo cliente individual.

    Integra PreparadorDados e RegressaoLinearMultiplaManual para permitir
    que o usuário informe os dados de um cliente e obtenha estimativas
    das três variáveis-alvo (propensão, permanência, churn).

    Responsabilidade única: receber um dicionário de atributos de um
    cliente, normalizar os valores com os parâmetros do treino e
    gerar as previsões do modelo sem data leakage.

    Atributos:
        preparador (PreparadorDados): Instância já com preparar() executado
            e parâmetros de normalização disponíveis.
        modelos (dict[str, Any]): Dicionário de modelos treinados,
            mapeando o nome do alvo para uma instância de
            RegressaoLinearMultiplaManual.

    Exemplo:
        from predicao import PreparadorDados, GeradorPrevisao
        from modelo import RegressaoLinearMultiplaManual

        df = GeradorBaseSintetica(42).gerar(500)
        prep = PreparadorDados()
        res = prep.preparar(df, alvo="propensao_contratacao")

        modelo = RegressaoLinearMultiplaManual("propensao_contratacao")
        modelo.treinar(res["X_treino"], res["y_treino"])

        gerador = GeradorPrevisao(prep, {"propensao_contratacao": modelo})
        cliente = {
            "idade": 35, "renda_codigo": 3, "tempo_emprego": 8,
            "possui_imovel": 1, "possui_veiculo": 1, "credito_score": 3,
            "quantidade_filhos": 2, "possui_seguro": 1, "quantidade_seguros_ativos": 2
        }
        resultado = gerador.prever(cliente)
        print(resultado["propensao_contratacao"])
    """

    def __init__(
        self,
        preparador: "PreparadorDados",
        modelos: dict[str, Any],
    ) -> None:
        """
        Inicializa o gerador com preparador e modelos treinados.

        Parâmetros:
            preparador (PreparadorDados): Instância que já executou preparar().
                Fornece os parâmetros de normalização (médias e desvios do treino).
            modelos (dict[str, Any]): Mapeamento {nome_alvo: modelo_treinado}.
                Cada modelo deve implementar prever_um(x).

        Exceções:
            ValueError: Se preparador não tiver sido executado.
            ValueError: Se o dicionário de modelos estiver vazio.
        """
        resultado = preparador.obter_resultado()  # Valida que preparar() foi chamado

        if not modelos:
            raise ValueError("O dicionário de modelos não pode ser vazio.")

        self._preparador: PreparadorDados = preparador
        self._modelos: dict[str, Any] = modelos
        self._params: dict[str, Any] = resultado["params_normalizacao"]
        self._colunas_preditoras: list[str] = resultado["colunas_preditoras"]

    def prever(
        self,
        registro: dict[str, float],
        alvos: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Gera previsões para um cliente individual em todos os alvos configurados.

        Fluxo interno:
            1. Valida que todas as colunas preditoras estão presentes.
            2. Normaliza o registro com os parâmetros do TREINO (anti-leakage).
            3. Aplica cada modelo treinado ao vetor normalizado.
            4. Retorna o dicionário com as previsões.

        Parâmetros:
            registro (dict[str, float]): Atributos do cliente.
                Deve conter todas as colunas preditoras usadas no treino.
            alvos (list[str] | None): Alvos a prever. Se None, prevê todos
                os modelos disponíveis em self._modelos.

        Retorno:
            dict com:
                Para cada alvo em alvos:
                    alvo (str) → {"previsao": float, "alvo": str}
                "registro_normalizado": np.ndarray (para inspeção/debug)

        Exceções:
            ValueError: Se alguma coluna preditora estiver ausente.
            ValueError: Se algum alvo solicitado não tiver modelo disponível.
        """
        # Valida colunas presentes no registro
        ausentes = [c for c in self._colunas_preditoras if c not in registro]
        if ausentes:
            raise ValueError(
                f"Colunas ausentes no registro do cliente: {ausentes}. "
                f"Colunas necessárias: {self._colunas_preditoras}"
            )

        alvos_usar = alvos if alvos is not None else list(self._modelos.keys())

        # Verifica que todos os alvos solicitados têm modelo disponível
        sem_modelo = [a for a in alvos_usar if a not in self._modelos]
        if sem_modelo:
            raise ValueError(
                f"Alvos sem modelo treinado: {sem_modelo}. "
                f"Disponíveis: {list(self._modelos.keys())}"
            )

        # Normaliza o registro usando os parâmetros do treino (anti-leakage).
        # O mesmo processo aplicado durante a preparação dos dados.
        x_norm = self._preparador.normalizar_novo_registro(registro, self._colunas_preditoras)

        resultado: dict[str, Any] = {"registro_normalizado": x_norm}

        for alvo in alvos_usar:
            modelo = self._modelos[alvo]
            previsao = modelo.prever_um(x_norm)
            resultado[alvo] = {
                "previsao": round(previsao, 4),
                "alvo": alvo,
            }

        return resultado

    def obter_modelos_disponiveis(self) -> list[str]:
        """
        Retorna a lista de alvos para os quais existem modelos treinados.

        Retorno:
            list[str]: Nomes dos alvos com modelos disponíveis.
        """
        return list(self._modelos.keys())
