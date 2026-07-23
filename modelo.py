# -*- coding: utf-8 -*-
"""
modelo.py — Regressão Linear Múltipla Manual
============================================
Implementação matemática completa da regressão linear múltipla
via equação normal com pseudoinversa de Moore-Penrose.

REGRA FUNDAMENTAL DO PROJETO:
    É expressamente proibido usar scikit-learn, TensorFlow, Keras,
    PyTorch, XGBoost, LightGBM, CatBoost ou qualquer biblioteca
    que forneça modelos preditivos prontos.
    Toda a álgebra linear é implementada diretamente com NumPy.

FUNDAMENTAÇÃO MATEMÁTICA:

    Modelo de regressão linear múltipla:
        ŷ = β₀ + β₁x₁ + β₂x₂ + ... + βₚxₚ

    Em notação matricial:
        ŷ = X_aug · β

    Onde X_aug é a matriz de design com coluna de 1s (intercepto):
        X_aug = [1 | X]   → shape (n, p+1)
        β = [β₀, β₁, ..., βₚ]ᵀ → shape (p+1,)

    Equação normal (solução analítica exata de mínimos quadrados):
        β = (XᵀX)⁻¹ · Xᵀ · y

    Na prática, usamos a pseudoinversa de Moore-Penrose (pinv),
    pois ela é numericamente estável mesmo quando XᵀX é singular
    (colinearidade perfeita entre preditoras). A pseudoinversa
    generaliza a inversa usual e minimiza ‖β‖₂ entre todas as
    soluções possíveis de mínimos quadrados.

    Implementação:
        β = pinv(X_aug) · y = pinv(XᵀX) · Xᵀ · y

MÉTRICAS DE AVALIAÇÃO implementadas:
    MAE  — Erro Absoluto Médio:   (1/n) Σ|yi - ŷi|
    MSE  — Erro Quadrático Médio: (1/n) Σ(yi - ŷi)²
    RMSE — Raiz do MSE:            √MSE
    R²   — Coeficiente de Determinação:
           1 - [Σ(yi - ŷi)²] / [Σ(yi - ȳ)²]
           Mede a proporção da variância do alvo explicada pelo modelo.
           R² = 1.0 → ajuste perfeito; R² ≤ 0 → modelo pior que a média.

Classe principal:
    RegressaoLinearMultiplaManual

Uso:
    from modelo import RegressaoLinearMultiplaManual

    modelo = RegressaoLinearMultiplaManual()
    modelo.treinar(X_treino, y_treino)
    previsoes = modelo.prever(X_teste)
    metricas = modelo.calcular_metricas(y_teste, previsoes)
    print(metricas)
"""

import math
from typing import Any

import numpy as np


# ============================================================
# Classe principal — Regressão Linear Múltipla Manual
# ============================================================

class RegressaoLinearMultiplaManual:
    """
    Regressão linear múltipla implementada manualmente via equação normal
    com pseudoinversa de Moore-Penrose.

    Após treinar(), o modelo armazena os coeficientes β e pode:
        - Prever valores para novos dados (prever / prever_um)
        - Calcular métricas de qualidade (calcular_metricas)
        - Expor os coeficientes e o intercepto individualmente
        - Gerar um resumo textual do modelo treinado (resumo)

    A normalização dos dados (Z-score) é responsabilidade do
    PreparadorDados (predicao.py). Este módulo recebe X já normalizado
    e trabalha exclusivamente com álgebra linear.

    Atributos (disponíveis após treinar()):
        _coeficientes (np.ndarray): Vetor β = [β₀, β₁, ..., βₚ]
            shape (p+1,) onde p é o número de preditoras.
        _treinado (bool): True após treinar() ser chamado com sucesso.
        _n_features (int): Número de variáveis preditoras (sem intercepto).
        _alvo (str): Nome da variável-alvo (para exibição).
        _n_treino (int): Número de amostras usadas no treinamento.

    Exemplo completo:
        from gerador_base import GeradorBaseSintetica
        from predicao import PreparadorDados
        from modelo import RegressaoLinearMultiplaManual

        df = GeradorBaseSintetica(42).gerar(500)
        prep = PreparadorDados()
        res = prep.preparar(df, alvo="propensao_contratacao")

        modelo = RegressaoLinearMultiplaManual()
        modelo.treinar(res["X_treino"], res["y_treino"])
        previsoes = modelo.prever(res["X_teste"])
        metricas = modelo.calcular_metricas(res["y_teste"], previsoes)
        print(modelo.resumo())
    """

    def __init__(self, nome_alvo: str = "alvo") -> None:
        """
        Inicializa o modelo sem coeficientes (não treinado).

        Parâmetros:
            nome_alvo (str): Nome da variável-alvo para exibição
                nos relatórios. Não afeta o treinamento.
        """
        self._coeficientes: np.ndarray | None = None
        self._treinado: bool = False
        self._n_features: int = 0
        self._alvo: str = nome_alvo
        self._n_treino: int = 0

    # ----------------------------------------------------------
    # Propriedades públicas
    # ----------------------------------------------------------

    @property
    def treinado(self) -> bool:
        """Indica se o modelo já foi treinado."""
        return self._treinado

    @property
    def intercepto(self) -> float:
        """
        Retorna o intercepto β₀ do modelo.

        Exceções:
            ValueError: Se o modelo não foi treinado.
        """
        self._verificar_treinado()
        return float(self._coeficientes[0])

    @property
    def coeficientes(self) -> np.ndarray:
        """
        Retorna os coeficientes das preditoras β₁, ..., βₚ (sem intercepto).

        Retorno:
            np.ndarray: shape (p,) com os coeficientes de cada feature.

        Exceções:
            ValueError: Se o modelo não foi treinado.
        """
        self._verificar_treinado()
        return self._coeficientes[1:].copy()

    @property
    def coeficientes_completos(self) -> np.ndarray:
        """
        Retorna o vetor β completo incluindo o intercepto β₀.

        Retorno:
            np.ndarray: shape (p+1,) → [β₀, β₁, ..., βₚ].
        """
        self._verificar_treinado()
        return self._coeficientes.copy()

    # ----------------------------------------------------------
    # Treinamento
    # ----------------------------------------------------------

    def treinar(
        self,
        X: np.ndarray,
        y: np.ndarray,
        nomes_features: list[str] | None = None,
    ) -> "RegressaoLinearMultiplaManual":
        """
        Calcula os coeficientes da regressão via equação normal com pseudoinversa.

        IMPLEMENTAÇÃO MANUAL (sem sklearn):
            1. Adiciona coluna de 1s à esquerda de X → matriz de design X_aug
            2. Calcula β = pinv(X_aug) · y
               Equivalente a β = (X_augᵀ X_aug)⁻¹ X_augᵀ y mas numericamente
               mais estável pois não eleva o número de condicionamento ao quadrado.

        Parâmetros:
            X (np.ndarray): Matriz de features normalizada, shape (n, p).
                Deve conter apenas valores finitos (sem NaN ou Inf).
            y (np.ndarray): Vetor de valores reais da variável-alvo, shape (n,).
            nomes_features (list[str] | None): Nomes das features para o resumo.
                Não afeta o cálculo.

        Retorno:
            self: Permite encadeamento de chamadas.

        Exceções:
            ValueError: Se X ou y contiverem NaN/Inf.
            ValueError: Se as dimensões de X e y forem incompatíveis.
            ValueError: Se n < p+2 (dados insuficientes para estimar p+1 coeficientes).
        """
        self._validar_arrays_treino(X, y)

        n, p = X.shape

        # Garante que y seja 1D
        y_flat = y.flatten()

        # Constrói a matriz de design aumentada: adiciona coluna de 1s (intercepto).
        # A coluna de 1s representa x₀ = 1 para todos os registros, permitindo
        # que β₀ seja estimado como parte do mesmo sistema linear.
        # Shape resultante: (n, p+1)
        uns = np.ones((n, 1), dtype=float)
        X_aug = np.hstack([uns, X])

        # EQUAÇÃO NORMAL — solução de mínimos quadrados via pseudoinversa.
        # np.linalg.pinv(X_aug) calcula a pseudoinversa de Moore-Penrose,
        # que é equivalente a (X_augᵀ X_aug)⁻¹ X_augᵀ quando X_aug tem posto completo.
        # Quando há colinearidade (posto deficiente), a pseudoinversa ainda
        # fornece a solução de mínima norma, evitando a exceção de matriz singular.
        beta = np.linalg.pinv(X_aug) @ y_flat

        self._coeficientes = beta
        self._treinado = True
        self._n_features = p
        self._n_treino = n
        self._nomes_features = nomes_features or [f"x{i}" for i in range(1, p + 1)]

        return self

    # ----------------------------------------------------------
    # Previsão
    # ----------------------------------------------------------

    def prever(self, X: np.ndarray) -> np.ndarray:
        """
        Gera previsões para um conjunto de registros.

        Aplica: ŷ = X_aug · β  (produto matricial)

        Parâmetros:
            X (np.ndarray): Matriz de features normalizada, shape (n, p).
                Deve ter o mesmo número de colunas usado no treino.

        Retorno:
            np.ndarray: Vetor de previsões, shape (n,).

        Exceções:
            ValueError: Se o modelo não foi treinado.
            ValueError: Se X tiver número de colunas diferente do treino.
            ValueError: Se X contiver NaN ou Inf.
        """
        self._verificar_treinado()
        self._validar_array_previsao(X)

        n = X.shape[0]
        uns = np.ones((n, 1), dtype=float)
        X_aug = np.hstack([uns, X])

        # ŷ = X_aug · β (multiplicação matriz-vetor)
        return X_aug @ self._coeficientes

    def prever_um(self, x: np.ndarray) -> float:
        """
        Gera a previsão para um único registro.

        Parâmetros:
            x (np.ndarray): Vetor de features normalizado, shape (p,) ou (1, p).

        Retorno:
            float: Valor previsto para o registro.

        Exceções:
            ValueError: Se x tiver número de elementos diferente do treino.
        """
        # Garante que x seja 2D (linha única) para reutilizar prever()
        x_2d = x.reshape(1, -1) if x.ndim == 1 else x
        resultado = self.prever(x_2d)
        return float(resultado[0])

    # ----------------------------------------------------------
    # Métricas de avaliação
    # ----------------------------------------------------------

    def calcular_metricas(
        self,
        y_real: np.ndarray,
        y_previsto: np.ndarray,
    ) -> dict[str, Any]:
        """
        Calcula as métricas de avaliação do modelo de regressão.

        FÓRMULAS IMPLEMENTADAS:

            MAE  = (1/n) × Σ|yi - ŷi|
                → Interpretação: erro médio em unidades do alvo.
                → Menos sensível a outliers que o RMSE.

            MSE  = (1/n) × Σ(yi - ŷi)²
                → Penaliza erros grandes quadraticamente.
                → Unidade: alvo².

            RMSE = √MSE
                → Mesma unidade do alvo. Mais intuitivo que o MSE.
                → Mais sensível a erros grandes que o MAE.

            R²   = 1 - SS_res / SS_tot
                   SS_res = Σ(yi - ŷi)²   (variância residual)
                   SS_tot = Σ(yi - ȳ)²    (variância total)
                → R² = 1.0 → modelo perfeito.
                → R² = 0.0 → modelo equivalente a prever sempre a média.
                → R² < 0.0 → modelo pior que a média (possível com teste).

        Parâmetros:
            y_real (np.ndarray): Valores reais, shape (n,).
            y_previsto (np.ndarray): Valores previstos pelo modelo, shape (n,).

        Retorno:
            dict com as chaves:
                "mae"       (float): Erro Absoluto Médio
                "mse"       (float): Erro Quadrático Médio
                "rmse"      (float): Raiz do Erro Quadrático Médio
                "r2"        (float): Coeficiente de Determinação
                "n"         (int):   Número de amostras avaliadas
                "ss_res"    (float): Soma dos quadrados dos resíduos
                "ss_tot"    (float): Soma total dos quadrados

        Exceções:
            ValueError: Se os arrays tiverem tamanhos diferentes.
            ValueError: Se algum array contiver NaN ou Inf.
        """
        y_real = np.asarray(y_real, dtype=float).flatten()
        y_previsto = np.asarray(y_previsto, dtype=float).flatten()

        if y_real.shape != y_previsto.shape:
            raise ValueError(
                f"Shapes incompatíveis: y_real={y_real.shape}, "
                f"y_previsto={y_previsto.shape}."
            )

        for nome, arr in (("y_real", y_real), ("y_previsto", y_previsto)):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"'{nome}' contém NaN ou Inf.")

        n = len(y_real)
        residuos = y_real - y_previsto

        mae = float(np.mean(np.abs(residuos)))
        mse = float(np.mean(residuos ** 2))
        rmse = math.sqrt(mse)

        # SS_res: soma dos quadrados dos resíduos (variância não explicada)
        ss_res = float(np.sum(residuos ** 2))
        # SS_tot: variância total (dispersão ao redor da média)
        media_real = float(np.mean(y_real))
        ss_tot = float(np.sum((y_real - media_real) ** 2))

        # R² pode ser negativo quando o modelo é pior que a média simples.
        # ss_tot = 0 ocorre quando todos os valores reais são idênticos;
        # nesse caso, R² é indefinido — retornamos None.
        r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-10 else None

        return {
            "mae": round(mae, 6),
            "mse": round(mse, 6),
            "rmse": round(rmse, 6),
            "r2": round(float(r2), 6) if r2 is not None else None,
            "n": n,
            "ss_res": round(ss_res, 6),
            "ss_tot": round(ss_tot, 6),
        }

    # ----------------------------------------------------------
    # Relatório textual
    # ----------------------------------------------------------

    def resumo(self, nomes_features: list[str] | None = None) -> str:
        """
        Retorna um resumo textual legível do modelo treinado.

        Exibe o intercepto, os coeficientes de cada preditora
        e informações gerais do treinamento.

        Parâmetros:
            nomes_features (list[str] | None): Nomes das preditoras.
                Se None, usa os nomes armazenados no treino.

        Retorno:
            str: Texto formatado com os detalhes do modelo.

        Exceções:
            ValueError: Se o modelo não foi treinado.
        """
        self._verificar_treinado()

        nomes = nomes_features or self._nomes_features
        linhas = [
            "=" * 55,
            f"  MODELO: Regressão Linear Múltipla Manual",
            f"  Alvo  : {self._alvo}",
            f"  Treino: {self._n_treino} amostras | {self._n_features} preditoras",
            "=" * 55,
            f"  Intercepto (β₀): {self._coeficientes[0]:+.6f}",
            "-" * 55,
        ]

        for i, (nome, coef) in enumerate(
            zip(nomes, self._coeficientes[1:]), start=1
        ):
            linhas.append(f"  β{i:02d} [{nome:28s}]: {coef:+.6f}")

        linhas.append("=" * 55)
        return "\n".join(linhas)

    def obter_parametros(self) -> dict[str, Any]:
        """
        Retorna os parâmetros do modelo em formato serializável.

        Útil para salvar o modelo em JSON via utils.salvar_json().

        Retorno:
            dict com:
                "intercepto"   : float
                "coeficientes" : list[float] (sem intercepto)
                "n_features"   : int
                "n_treino"     : int
                "alvo"         : str
                "nomes_features": list[str]

        Exceções:
            ValueError: Se o modelo não foi treinado.
        """
        self._verificar_treinado()
        return {
            "intercepto": float(self._coeficientes[0]),
            "coeficientes": self._coeficientes[1:].tolist(),
            "n_features": self._n_features,
            "n_treino": self._n_treino,
            "alvo": self._alvo,
            "nomes_features": self._nomes_features,
        }

    @classmethod
    def de_parametros(cls, parametros: dict[str, Any]) -> "RegressaoLinearMultiplaManual":
        """
        Reconstrói um modelo a partir de parâmetros salvos.

        Permite carregar um modelo previamente treinado e salvo em JSON,
        sem necessidade de retreinar.

        Parâmetros:
            parametros (dict): Dicionário no formato de obter_parametros().

        Retorno:
            RegressaoLinearMultiplaManual: Instância reconstruída com os
                coeficientes originais.

        Exceções:
            KeyError: Se alguma chave obrigatória estiver ausente.
        """
        chaves = ["intercepto", "coeficientes", "n_features", "alvo"]
        for chave in chaves:
            if chave not in parametros:
                raise KeyError(f"Parâmetro obrigatório ausente: '{chave}'")

        modelo = cls(nome_alvo=parametros["alvo"])
        beta = [parametros["intercepto"]] + list(parametros["coeficientes"])
        modelo._coeficientes = np.array(beta, dtype=float)
        modelo._treinado = True
        modelo._n_features = parametros["n_features"]
        modelo._n_treino = parametros.get("n_treino", 0)
        modelo._nomes_features = parametros.get(
            "nomes_features",
            [f"x{i}" for i in range(1, parametros["n_features"] + 1)]
        )
        return modelo

    # ----------------------------------------------------------
    # Validações internas
    # ----------------------------------------------------------

    def _verificar_treinado(self) -> None:
        """Lança ValueError se o modelo não foi treinado."""
        if not self._treinado:
            raise ValueError(
                "O modelo não foi treinado. Execute treinar() antes de usar este método."
            )

    def _validar_arrays_treino(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Valida os arrays X e y antes do treinamento.

        Exceções:
            ValueError: Para qualquer inconsistência detectada.
        """
        if X.ndim != 2:
            raise ValueError(f"X deve ser 2D. Recebido: {X.ndim}D.")

        if y.ndim not in (1, 2):
            raise ValueError(f"y deve ser 1D ou 2D. Recebido: {y.ndim}D.")

        n_x = X.shape[0]
        n_y = y.flatten().shape[0]
        if n_x != n_y:
            raise ValueError(
                f"Número de amostras incompatível: X tem {n_x} linhas, "
                f"y tem {n_y} elementos."
            )

        n, p = X.shape
        # Para estimar p+1 coeficientes (p features + intercepto),
        # precisamos de pelo menos p+2 amostras para ter graus de liberdade.
        if n < p + 2:
            raise ValueError(
                f"Dados insuficientes: {n} amostras para {p} features. "
                f"Mínimo necessário: {p + 2} amostras."
            )

        for nome, arr in (("X", X), ("y", y)):
            if not np.all(np.isfinite(arr)):
                raise ValueError(
                    f"'{nome}' contém NaN ou Inf. "
                    f"Certifique-se de que os dados foram normalizados corretamente."
                )

    def _validar_array_previsao(self, X: np.ndarray) -> None:
        """
        Valida o array X antes da previsão.

        Exceções:
            ValueError: Se X for incompatível com o modelo treinado.
        """
        if X.ndim != 2:
            raise ValueError(f"X deve ser 2D para prever(). Recebido: {X.ndim}D.")

        if X.shape[1] != self._n_features:
            raise ValueError(
                f"Número de features incompatível: esperado {self._n_features}, "
                f"recebido {X.shape[1]}."
            )

        if not np.all(np.isfinite(X)):
            raise ValueError("X contém NaN ou Inf.")
