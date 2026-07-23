# -*- coding: utf-8 -*-
"""
main.py — Ponto de Entrada e Orquestrador do Sistema
=====================================================
Módulo principal responsável por:
    1. Verificar a versão do Python (3.11+)
    2. Garantir a estrutura de diretórios necessária
    3. Verificar e instalar automaticamente as dependências permitidas (numpy, pandas, matplotlib)
    4. Inicializar o sistema de logging (logs/sistema.log)
    5. Iniciar a interface gráfica em Tkinter (12 Abas)

Responsabilidade única: orquestrar a inicialização do sistema
e garantir que todas as precondições sejam atendidas antes
de abrir a interface gráfica.
"""

import sys
import os
import io
import subprocess

# Garante que o terminal do Windows use UTF-8 para evitar erros de encoding
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from utils import registrar_log, garantir_pasta


VERSAO_MINIMA = (3, 11)
DEPENDENCIAS_PERMITIDAS: list[str] = ["numpy", "pandas", "matplotlib"]
DEPENDENCIAS_PROIBIDAS: list[str] = [
    "sklearn", "scikit-learn", "tensorflow", "keras",
    "torch", "xgboost", "lightgbm", "catboost", "seaborn",
]


def verificar_versao_python() -> None:
    """Verifica se a versão do Python é 3.11 ou superior."""
    versao_atual = sys.version_info
    if versao_atual < VERSAO_MINIMA:
        msg = (
            f"\n❌ Versão do Python incompatível.\n"
            f"   Versão atual:   {versao_atual.major}.{versao_atual.minor}.{versao_atual.micro}\n"
            f"   Versão mínima:  {VERSAO_MINIMA[0]}.{VERSAO_MINIMA[1]}\n"
        )
        print(msg)
        registrar_log(f"Versão incompatível do Python: {versao_atual}", "ERROR")
        sys.exit(1)


def verificar_e_instalar_dependencias() -> bool:
    """
    Verifica a presença das dependências permitidas (numpy, pandas, matplotlib).
    Se alguma biblioteca estiver ausente, tenta instalá-la automaticamente via pip.
    """
    ausentes: list[str] = []
    for dep in DEPENDENCIAS_PERMITIDAS:
        try:
            __import__(dep)
        except ImportError:
            ausentes.append(dep)

    if not ausentes:
        registrar_log("Todas as dependências permitidas estão instaladas.", "INFO")
        return True

    print(f"\n[AVISO] Dependências ausentes detectadas: {', '.join(ausentes)}")
    print("        Iniciando instalação automática via pip...")
    registrar_log(f"Dependências ausentes: {ausentes}. Tentando instalação automática.", "WARNING")

    for dep in ausentes:
        try:
            print(f" -> Instalando {dep}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", dep])
            print(f" -> {dep} instalado com sucesso!")
            registrar_log(f"Pacote '{dep}' instalado automaticamente com sucesso.", "INFO")
        except Exception as e:
            msg_erro = f"Falha ao instalar automaticamente a dependência '{dep}': {e}"
            print(f"\n[ERRO] {msg_erro}")
            registrar_log(msg_erro, "ERROR")
            print("       Instale as dependências manualmente via 'pip install -r requisitos.txt'.\n")
            return False

    return True


def garantir_estrutura_pastas() -> None:
    """Garante que todas as pastas necessárias existam."""
    raiz = os.path.dirname(os.path.abspath(__file__))
    pastas = [
        os.path.join(raiz, "dados"),
        os.path.join(raiz, "exportacoes", "relatorios"),
        os.path.join(raiz, "exportacoes", "graficos"),
        os.path.join(raiz, "logs"),
    ]
    for p in pastas:
        garantir_pasta(p)


if __name__ == "__main__":
    registrar_log("=== Inicializando o MVP de Análise Preditiva para Seguros ===", "INFO")

    # 1. Verificar versão do Python
    verificar_versao_python()
    print(f"\n[OK] Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} - versão compatível.")

    # 2. Garantir estrutura de pastas
    try:
        garantir_estrutura_pastas()
        print("[OK] Estrutura de pastas verificada.")
        registrar_log("Estrutura de pastas verificada.", "INFO")
    except OSError as e:
        print(f"[ERRO] Não foi possível criar estrutura de pastas: {e}")
        registrar_log(f"Erro ao criar estrutura de pastas: {e}", "ERROR")
        sys.exit(1)

    # 3. Verificar/Instalar dependências automaticamente
    if not verificar_e_instalar_dependencias():
        print("[ERRO] Não foi possível inicializar a aplicação devido a falha nas dependências.\n")
        sys.exit(1)

    print("[OK] Dependências verificadas.")

    # 4. Inicializar a Interface Gráfica
    print("\n[OK] Inicializando a Interface Gráfica do MVP de Análise Preditiva...")
    registrar_log("Inicializando interface gráfica Tkinter...", "INFO")

    from interface import AplicacaoMVP
    app = AplicacaoMVP()
    app.mainloop()
