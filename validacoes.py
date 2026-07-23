# -*- coding: utf-8 -*-
"""
validacoes.py — Validação de Dados e Formulários
=================================================
Módulo responsável pela validação rigorosa de dados de entrada da interface
e parâmetros fornecidos pelo usuário.

Responsabilidade única: verificar se as entradas fornecidas pelo usuário
são válidas antes de repassá-las aos módulos de negócio do sistema.
"""

from typing import Any, Tuple, Dict


def validar_inteiro(valor_str: str, nome_campo: str, min_val: int | None = None, max_val: int | None = None) -> Tuple[bool, int, str]:
    """
    Valida se uma string é um número inteiro válido dentro dos limites numéricos informados.

    Retorno:
        Tuple[bool, int, str]: (sucesso, valor_convertido, mensagem_erro)
    """
    try:
        val = int(valor_str)
        if min_val is not None and val < min_val:
            return False, 0, f"O campo '{nome_campo}' deve ser maior ou igual a {min_val}."
        if max_val is not None and val > max_val:
            return False, 0, f"O campo '{nome_campo}' deve ser menor ou igual a {max_val}."
        return True, val, ""
    except ValueError:
        return False, 0, f"O campo '{nome_campo}' deve ser um número inteiro válido."


def validar_float(valor_str: str, nome_campo: str, min_val: float | None = None, max_val: float | None = None) -> Tuple[bool, float, str]:
    """
    Valida se uma string é um número decimal válido (float) dentro dos limites informados.

    Retorno:
        Tuple[bool, float, str]: (sucesso, valor_convertido, mensagem_erro)
    """
    try:
        # Substitui vírgula por ponto para aceitar notação brasileira
        valor_limpo = valor_str.replace(',', '.')
        val = float(valor_limpo)
        if min_val is not None and val < min_val:
            return False, 0.0, f"O campo '{nome_campo}' deve ser maior ou igual a {min_val}."
        if max_val is not None and val > max_val:
            return False, 0.0, f"O campo '{nome_campo}' deve ser menor ou igual a {max_val}."
        return True, val, ""
    except ValueError:
        return False, 0.0, f"O campo '{nome_campo}' deve ser um número decimal válido."


def validar_parametros_geracao(qtd_str: str, semente_str: str) -> Tuple[bool, Dict[str, int], str]:
    """
    Valida os parâmetros de geração de dados sintéticos.

    Retorno:
        Tuple[bool, dict, str]: (sucesso, {'quantidade': int, 'semente': int}, mensagem_erro)
    """
    ok_qtd, qtd, msg_qtd = validar_inteiro(qtd_str, "Quantidade de Registros", min_val=10, max_val=10000)
    if not ok_qtd:
        return False, {}, msg_qtd

    ok_sem, sem, msg_sem = validar_inteiro(semente_str, "Semente Aleatória", min_val=0, max_val=999999)
    if not ok_sem:
        return False, {}, msg_sem

    return True, {"quantidade": qtd, "semente": sem}, ""


def validar_formulario_cliente(dados_dict: Dict[str, str]) -> Tuple[bool, Dict[str, float], str]:
    """
    Valida o formulário de previsão de novo cliente individual.

    Parâmetros:
        dados_dict (Dict[str, str]): Dicionário com os campos preenchidos em texto na interface.

    Retorno:
        Tuple[bool, Dict[str, float], str]: (sucesso, dados_normalizados_dict, mensagem_erro)
    """
    regras = {
        "idade": ("Idade", 18, 100, "int"),
        "renda_codigo": ("Código de Renda", 1, 5, "int"),
        "tempo_emprego": ("Tempo de Emprego (anos)", 0, 60, "float"),
        "possui_imovel": ("Possui Imóvel", 0, 1, "int"),
        "possui_veiculo": ("Possui Veículo", 0, 1, "int"),
        "credito_score": ("Score de Crédito", 1, 4, "int"),
        "quantidade_filhos": ("Quantidade de Filhos", 0, 15, "int"),
        "possui_seguro": ("Possui Seguro Ativo", 0, 1, "int"),
        "quantidade_seguros_ativos": ("Qtd. Seguros Ativos", 0, 10, "int"),
    }

    dados_convertidos: Dict[str, float] = {}

    for campo, (rotulo, min_v, max_v, tipo) in regras.items():
        if campo not in dados_dict or not str(dados_dict[campo]).strip():
            return False, {}, f"O campo '{rotulo}' é obrigatório."

        valor_raw = str(dados_dict[campo]).strip()

        if tipo == "int":
            ok, val_int, msg = validar_inteiro(valor_raw, rotulo, min_v, max_v)
            if not ok:
                return False, {}, msg
            dados_convertidos[campo] = float(val_int)
        else:
            ok, val_flt, msg = validar_float(valor_raw, rotulo, min_v, max_v)
            if not ok:
                return False, {}, msg
            dados_convertidos[campo] = val_flt

    return True, dados_convertidos, ""
