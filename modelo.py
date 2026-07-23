"""
modelo.py — Regressão Linear Múltipla Manual
============================================
Módulo responsável pela implementação matemática completa da
regressão linear múltipla, sem uso de qualquer biblioteca de
Machine Learning (scikit-learn, TensorFlow, PyTorch etc.).

Responsabilidade única: implementar a equação normal de regressão
linear múltipla por álgebra linear pura com NumPy.

Equação implementada:
    ŷ = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ

Cálculo dos coeficientes (pseudoinversa):
    β = pinv(XᵀX) · Xᵀy

Classe principal:
    RegressaoLinearMultiplaManual: Treina, prevê e avalia o modelo
        de regressão linear múltipla de forma completamente manual.

Uso:
    from modelo import RegressaoLinearMultiplaManual
    modelo = RegressaoLinearMultiplaManual()
    modelo.treinar(X_treino, y_treino)
    previsoes = modelo.prever(X_teste)
    metricas = modelo.calcular_metricas(y_teste, previsoes)
"""

# ============================================================
# Implementação será realizada na Etapa 5.
# ============================================================
