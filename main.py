# -*- coding: utf-8 -*-
"""
main.py — Ponto de Entrada e Orquestrador do Sistema
=====================================================
Módulo principal responsável por:
    1. Verificar a versão do Python (3.11+)
    2. Verificar e instalar as dependências permitidas
    3. Criar a estrutura de pastas necessária
    4. Inicializar o sistema de logging
    5. Iniciar a interface gráfica

Responsabilidade única: orquestrar a inicialização do sistema
e garantir que todas as precondições sejam atendidas antes
de abrir a interface gráfica.

Execução:
    python main.py

Autor: MVP de Análise Preditiva para Seguros
Versão: 0.1.0 — Etapa 2 (Estrutura)
"""

import sys
import os
import io

# Garante que o terminal do Windows use UTF-8 para evitar erros de encoding
# com caracteres especiais nos prints de status do sistema.
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


# ============================================================
# Verificação mínima da versão do Python
# ============================================================

VERSAO_MINIMA = (3, 11)

def verificar_versao_python() -> None:
    """
    Verifica se a versão do Python atende ao requisito mínimo.

    Objetivo:
        Garantir que o sistema seja executado apenas em Python 3.11+,
        pois utiliza recursos de tipo e sintaxe modernos.

    Retorno:
        None

    Exceções:
        SystemExit: Se a versão for inferior ao mínimo exigido.
    """
    versao_atual = sys.version_info
    if versao_atual < VERSAO_MINIMA:
        print(
            f"\n❌ Versão do Python incompatível.\n"
            f"   Versão atual:   {versao_atual.major}.{versao_atual.minor}.{versao_atual.micro}\n"
            f"   Versão mínima:  {VERSAO_MINIMA[0]}.{VERSAO_MINIMA[1]}\n\n"
            f"   Por favor, atualize o Python em: https://www.python.org\n"
        )
        sys.exit(1)


# ============================================================
# Verificação das dependências permitidas
# (Implementação completa na Etapa 6)
# ============================================================

DEPENDENCIAS_PERMITIDAS: list[str] = ["numpy", "pandas", "matplotlib"]
DEPENDENCIAS_PROIBIDAS: list[str] = [
    "sklearn", "scikit-learn", "tensorflow", "keras",
    "torch", "xgboost", "lightgbm", "catboost", "seaborn",
]


def verificar_dependencias() -> bool:
    """
    Verifica se as bibliotecas permitidas estão instaladas.

    Objetivo:
        Checar se numpy, pandas e matplotlib estão disponíveis.
        Caso não estejam, informar o usuário e retornar False.
        A instalação automática será implementada na Etapa 6.

    Retorno:
        bool: True se todas as dependências estiverem disponíveis,
              False caso contrário.
    """
    ausentes: list[str] = []
    for dep in DEPENDENCIAS_PERMITIDAS:
        try:
            __import__(dep)
        except ImportError:
            ausentes.append(dep)

    if ausentes:
        print(
            f"\n⚠  Dependências ausentes: {', '.join(ausentes)}\n"
            f"   Execute: pip install {' '.join(ausentes)}\n"
            f"   Ou aguarde a Etapa 6 para instalação automática.\n"
        )
        return False
    return True


# ============================================================
# Garantia da estrutura de pastas
# ============================================================

def garantir_estrutura_pastas() -> None:
    """
    Garante que todas as pastas necessárias existam.

    Objetivo:
        Criar as pastas dados/, exportacoes/relatorios/,
        exportacoes/graficos/ e logs/ se não existirem,
        permitindo que o sistema funcione corretamente.

    Retorno:
        None

    Exceções:
        OSError: Se não for possível criar uma pasta por falta de permissão.
    """
    # Determina o diretório raiz do projeto (onde main.py está)
    raiz = os.path.dirname(os.path.abspath(__file__))

    pastas: list[str] = [
        os.path.join(raiz, "dados"),
        os.path.join(raiz, "exportacoes", "relatorios"),
        os.path.join(raiz, "exportacoes", "graficos"),
        os.path.join(raiz, "logs"),
    ]

    for pasta in pastas:
        os.makedirs(pasta, exist_ok=True)


# ============================================================
# Ponto de entrada principal
# ============================================================

if __name__ == "__main__":
    # Etapa 1: Verificar versão do Python
    verificar_versao_python()

    print(f"\n[OK] Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} - versao compativel.")

    # Etapa 2: Garantir estrutura de pastas
    try:
        garantir_estrutura_pastas()
        print("[OK] Estrutura de pastas verificada.")
    except OSError as e:
        print(f"[ERRO] Nao foi possivel criar estrutura de pastas: {e}")
        sys.exit(1)

    # Etapa 3: Verificar dependências
    if not verificar_dependencias():
        print("[AVISO] Execute o sistema apos instalar as dependencias.")
        print("        A instalacao automatica estara disponivel na Etapa 6.\n")
        sys.exit(1)

    print("[OK] Dependencias verificadas.")

    # ============================================================
    # Interface gráfica — será inicializada na Etapa 6
    # ============================================================
    print(
        "\n[INFO] Sistema em construcao.\n"
        "       Estrutura da Etapa 2 validada com sucesso.\n"
        "       A interface grafica sera implementada na Etapa 6.\n"
    )
