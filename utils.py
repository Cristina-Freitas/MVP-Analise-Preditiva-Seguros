# -*- coding: utf-8 -*-
"""
utils.py — Funções Auxiliares Reutilizáveis
============================================
Módulo responsável por funções utilitárias que não pertencem
a nenhum módulo específico, mas são usadas por vários outros.

Responsabilidade única: centralizar utilitários genéricos e
reutilizáveis, evitando duplicação de lógica entre módulos.

Funções implementadas:
    garantir_pasta(): Cria pasta e subpastas se não existirem.
    salvar_json(): Salva dicionário em arquivo JSON formatado.
    carregar_json(): Carrega e valida arquivo JSON.
    formatar_numero(): Formata número com separadores BR.
    obter_caminho_raiz(): Retorna o caminho raiz do projeto.
    embaralhar_indices(): Embaralha índices com semente reprodutível.
    calcular_tempo_execucao(): Cronometra operações (usado como context manager).
    formatar_mensagem(): Formata mensagens para o console interno.

Uso:
    from utils import garantir_pasta, salvar_json, carregar_json
    garantir_pasta("exportacoes/relatorios")
"""

import json
import math
import os
import random
import time
from contextlib import contextmanager
from typing import Any, Generator


# ============================================================
# Caminhos e diretórios
# ============================================================

def obter_caminho_raiz() -> str:
    """
    Retorna o caminho absoluto da pasta raiz do projeto.

    Objetivo:
        Determinar o diretório onde main.py e os demais módulos
        estão localizados, permitindo que qualquer módulo construa
        caminhos absolutos de forma independente do diretório de execução.

    Retorno:
        str: Caminho absoluto da pasta raiz do projeto.

    Exemplo:
        raiz = obter_caminho_raiz()
        caminho_dados = os.path.join(raiz, "dados", "clientes.csv")
    """
    # __file__ aponta para utils.py, que está na raiz do projeto
    return os.path.dirname(os.path.abspath(__file__))


def garantir_pasta(caminho: str) -> None:
    """
    Garante que uma pasta (e todas as subpastas necessárias) exista.

    Objetivo:
        Criar recursivamente um diretório caso ele não exista,
        sem lançar exceção se já existir.

    Parâmetros:
        caminho (str): Caminho absoluto ou relativo da pasta a criar.

    Retorno:
        None

    Exceções:
        OSError: Se não for possível criar a pasta por falta de permissão
                 ou por outro erro do sistema operacional.

    Exemplo:
        garantir_pasta("exportacoes/relatorios")
        garantir_pasta(os.path.join(raiz, "logs"))
    """
    os.makedirs(caminho, exist_ok=True)


# ============================================================
# Serialização JSON
# ============================================================

def salvar_json(dados: dict[str, Any], caminho: str, recuo: int = 2) -> None:
    """
    Salva um dicionário em arquivo JSON formatado com indentação.

    Objetivo:
        Persistir estruturas de dados Python (coeficientes, parâmetros
        de normalização, mapeamentos etc.) em formato JSON legível,
        garantindo que a pasta de destino exista antes de gravar.

    Parâmetros:
        dados (dict): Dicionário a serializar.
        caminho (str): Caminho completo do arquivo .json de saída.
        recuo (int): Número de espaços de indentação no JSON (padrão: 2).

    Retorno:
        None

    Exceções:
        TypeError: Se o dicionário contiver tipos não serializáveis em JSON.
        OSError: Se não for possível criar ou gravar o arquivo.

    Exemplo:
        salvar_json({"coeficientes": [1.2, -0.5]}, "exportacoes/modelo.json")
    """
    pasta = os.path.dirname(caminho)
    if pasta:
        garantir_pasta(pasta)

    with open(caminho, "w", encoding="utf-8") as arquivo:
        json.dump(dados, arquivo, ensure_ascii=False, indent=recuo)


def carregar_json(caminho: str) -> dict[str, Any]:
    """
    Carrega e retorna o conteúdo de um arquivo JSON.

    Objetivo:
        Recuperar estruturas de dados previamente salvas (coeficientes,
        parâmetros de normalização etc.) com validação de existência do arquivo.

    Parâmetros:
        caminho (str): Caminho completo do arquivo .json a carregar.

    Retorno:
        dict: Dicionário com o conteúdo do arquivo JSON.

    Exceções:
        FileNotFoundError: Se o arquivo não existir no caminho informado.
        json.JSONDecodeError: Se o arquivo contiver JSON inválido.
        OSError: Se não for possível ler o arquivo.

    Exemplo:
        parametros = carregar_json("exportacoes/modelo.json")
        coeficientes = parametros["coeficientes"]
    """
    if not os.path.isfile(caminho):
        raise FileNotFoundError(
            f"Arquivo JSON não encontrado: '{caminho}'. "
            f"Verifique se o arquivo foi exportado anteriormente."
        )

    with open(caminho, "r", encoding="utf-8") as arquivo:
        return json.load(arquivo)


# ============================================================
# Formatação de números e mensagens
# ============================================================

def formatar_numero(valor: float, casas: int = 2, separador_milhar: bool = True) -> str:
    """
    Formata um número com casas decimais e separadores no padrão brasileiro.

    Objetivo:
        Exibir valores numéricos de forma legível na interface e nos relatórios,
        usando vírgula como separador decimal e ponto como separador de milhar.

    Parâmetros:
        valor (float): Número a formatar.
        casas (int): Quantidade de casas decimais (padrão: 2).
        separador_milhar (bool): Usar separador de milhar (padrão: True).

    Retorno:
        str: Número formatado como string.

    Exceções:
        ValueError: Se 'casas' for negativo.

    Exemplo:
        formatar_numero(1234.5678, casas=2)   # "1.234,57"
        formatar_numero(0.9123, casas=4)       # "0,9123"
        formatar_numero(42.0, casas=0)         # "42"
    """
    if casas < 0:
        raise ValueError(f"O número de casas decimais não pode ser negativo. Recebido: {casas}")

    arredondado = round(valor, casas)

    if separador_milhar:
        formatado = f"{arredondado:,.{casas}f}"
        # Converter do padrão EN (1,234.56) para BR (1.234,56)
        formatado = formatado.replace(",", "X").replace(".", ",").replace("X", ".")
    else:
        formatado = f"{arredondado:.{casas}f}".replace(".", ",")

    return formatado


def formatar_mensagem(tipo: str, texto: str) -> str:
    """
    Formata uma mensagem para exibição no console interno da aplicação.

    Objetivo:
        Padronizar o formato das mensagens de status do sistema,
        incluindo o tipo de mensagem e o timestamp.

    Parâmetros:
        tipo (str): Tipo da mensagem ("OK", "ERRO", "AVISO", "INFO", "DEBUG").
        texto (str): Texto da mensagem a exibir.

    Retorno:
        str: Mensagem formatada com timestamp e tipo.

    Exemplo:
        formatar_mensagem("OK", "Base gerada com sucesso.")
        # "[2025-01-15 10:30:00] [OK] Base gerada com sucesso."
    """
    import datetime
    agora = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tipo_fmt = tipo.upper().ljust(5)
    return f"[{agora}] [{tipo_fmt}] {texto}"


# ============================================================
# Embaralhamento reprodutível de índices
# ============================================================

def embaralhar_indices(quantidade: int, semente: int = 42) -> list[int]:
    """
    Gera uma lista de índices embaralhados de forma reprodutível.

    Objetivo:
        Criar uma permutação aleatória de índices para divisão
        treino/teste sem uso de train_test_split ou equivalente.
        A mesma semente sempre produz a mesma ordem.

    Parâmetros:
        quantidade (int): Número de índices a gerar (0 até quantidade-1).
        semente (int): Semente para reprodutibilidade (padrão: 42).

    Retorno:
        list[int]: Lista com índices de 0 a quantidade-1, embaralhados.

    Exceções:
        ValueError: Se 'quantidade' for menor ou igual a zero.

    Exemplo:
        indices = embaralhar_indices(10, semente=42)
        # [3, 0, 7, 1, 9, 5, 2, 8, 4, 6]  (ordem determinística)
    """
    if quantidade <= 0:
        raise ValueError(
            f"A quantidade de índices deve ser maior que zero. Recebido: {quantidade}"
        )

    indices = list(range(quantidade))
    rng_local = random.Random(semente)
    rng_local.shuffle(indices)
    return indices


# ============================================================
# Cronômetro de execução
# ============================================================

@contextmanager
def cronometrar(descricao: str = "Operação") -> Generator[None, None, None]:
    """
    Context manager para medir o tempo de execução de um bloco de código.

    Objetivo:
        Registrar o tempo decorrido em operações como geração de dados,
        treinamento e exportação, sem bloquear a interface gráfica.

    Parâmetros:
        descricao (str): Nome da operação para exibição no log.

    Retorno:
        Generator: Gerador para uso com a instrução 'with'.

    Exemplo:
        with cronometrar("Treinamento do modelo"):
            modelo.treinar(X, y)
        # Saída: "Treinamento do modelo concluído em 0.42s"
    """
    inicio = time.perf_counter()
    try:
        yield
    finally:
        duracao = time.perf_counter() - inicio
        print(formatar_mensagem("INFO", f"{descricao} concluído em {duracao:.3f}s"))


# ============================================================
# Validações matemáticas básicas
# ============================================================

def eh_finito(valor: float) -> bool:
    """
    Verifica se um número é finito (não é NaN, +inf ou -inf).

    Objetivo:
        Detectar valores problemáticos antes de usá-los em
        operações matemáticas ou gravar em arquivos.

    Parâmetros:
        valor (float): Número a verificar.

    Retorno:
        bool: True se o valor for finito, False caso contrário.

    Exemplo:
        eh_finito(3.14)       # True
        eh_finito(float('nan'))  # False
        eh_finito(float('inf'))  # False
    """
    return math.isfinite(valor)


def limitar_intervalo(valor: float, minimo: float, maximo: float) -> float:
    """
    Limita um valor ao intervalo [minimo, maximo].

    Objetivo:
        Garantir que pontuações de propensão, permanência e churn
        nunca ultrapassem os limites definidos pelo domínio.

    Parâmetros:
        valor (float): Valor a limitar.
        minimo (float): Limite inferior do intervalo.
        maximo (float): Limite superior do intervalo.

    Retorno:
        float: Valor limitado ao intervalo [minimo, maximo].

    Exceções:
        ValueError: Se minimo for maior que maximo.

    Exemplo:
        limitar_intervalo(105.0, 0.0, 100.0)  # 100.0
        limitar_intervalo(-5.0, 0.0, 100.0)   # 0.0
        limitar_intervalo(42.0, 0.0, 100.0)   # 42.0
    """
    if minimo > maximo:
        raise ValueError(
            f"O limite mínimo ({minimo}) não pode ser maior que o máximo ({maximo})."
        )
    return max(minimo, min(maximo, valor))


# ============================================================
# Sistema de Logging Centralizado
# ============================================================

import logging

_logger_configurado = False
_mensagens_console_gui = []

class MemoryConsoleHandler(logging.Handler):
    """Handler de Log que armazena mensagens em memória para exibição na aba Console da GUI."""
    def __init__(self):
        super().__init__()
        self.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))

    def emit(self, record):
        try:
            msg = self.format(record)
            _mensagens_console_gui.append(msg)
        except Exception:
            self.handleError(record)


def obter_mensagens_console_gui() -> list[str]:
    """Retorna as mensagens capturadas para a interface gráfica."""
    return list(_mensagens_console_gui)


def limpar_mensagens_console_gui() -> None:
    """Limpa o histórico do console na memória."""
    _mensagens_console_gui.clear()


def configurar_logger_sistema() -> logging.Logger:
    """
    Configura e retorna o logger principal da aplicação.
    Grava mensagens em 'logs/sistema.log' e no MemoryConsoleHandler.
    """
    global _logger_configurado
    logger = logging.getLogger("MVP_Seguros")
    logger.setLevel(logging.INFO)

    if not _logger_configurado:
        raiz = obter_caminho_raiz()
        pasta_logs = os.path.join(raiz, "logs")
        garantir_pasta(pasta_logs)
        arquivo_log = os.path.join(pasta_logs, "sistema.log")

        formatter = logging.Formatter("%(asctime)s [%(levelname)s] (%(filename)s:%(lineno)d) %(message)s", "%Y-%m-%d %H:%M:%S")

        # File Handler
        fh = logging.FileHandler(arquivo_log, encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

        # GUI Memory Handler
        gh = MemoryConsoleHandler()
        logger.addHandler(gh)

        _logger_configurado = True

    return logger


def registrar_log(mensagem: str, nivel: str = "INFO") -> None:
    """Registra uma mensagem no sistema de log."""
    logger = configurar_logger_sistema()
    nivel_upper = nivel.upper()
    if nivel_upper == "DEBUG":
        logger.debug(mensagem)
    elif nivel_upper == "WARNING" or nivel_upper == "AVISO":
        logger.warning(mensagem)
    elif nivel_upper == "ERROR" or nivel_upper == "ERRO":
        logger.error(mensagem)
    else:
        logger.info(mensagem)

