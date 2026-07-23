# -*- coding: utf-8 -*-
"""
gerador_base.py — Gerador da Base Sintética de Clientes
=======================================================
Módulo responsável pela geração probabilística e coerente da base
de dados sintética de clientes para análise preditiva de seguros.

Responsabilidade única: criar registros de clientes com atributos
que respeitam relações probabilísticas do domínio de seguros,
garantindo reprodutibilidade por meio de semente configurável.

POR QUE DADOS SINTÉTICOS?
    Dados reais de seguros são confidenciais e sujeitos a LGPD.
    Uma base sintética permite demonstrar os conceitos estatísticos
    e de regressão sem violar privacidade, desde que as relações
    entre as variáveis sejam realistas e coerentes com o domínio.

REGRA DO PROJETO: Utiliza apenas random, math, os e pandas.
Nenhuma biblioteca de Machine Learning é utilizada. A geração
probabilística é feita exclusivamente com o módulo `random`
da biblioteca padrão, que implementa o algoritmo Mersenne Twister.

ESTRATÉGIA DE GERAÇÃO:
    Os atributos de cada cliente são gerados em ordem de dependência:
    demografia → renda → vínculo → crédito → família → seguros → alvos.
    Cada etapa pode depender das anteriores, criando correlações naturais
    semelhantes às observadas em dados reais do setor de seguros.

VARIÁVEIS-ALVO (o que o modelo aprenderá a prever):
    1. propensao_contratacao (0-100): índice de probabilidade de o cliente
       contratar um novo seguro. Quanto maior, mais propenso.
    2. permanencia_estimada (meses): tempo previsto que o cliente
       manterá o relacionamento com a seguradora.
    3. risco_churn (0-100): índice de risco de cancelamento.  
       Quanto maior, maior a chance de o cliente deixar a seguradora.

Relações probabilísticas implementadas:
    - Renda mais alta → maior probabilidade de imóvel, veículo e seguros.
    - Crédito bom → maior propensão, menor churn, maior permanência.
    - Mais seguros ativos → maior permanência, menor churn.
    - Casado com filhos → maior propensão de contratação.
    - Idade influencia vínculo, patrimônio, propensão e churn.
    - Maior estabilidade profissional → maior permanência e menor churn.

Classe principal:
    GeradorBaseSintetica: Gera, valida e exporta a base sintética.

Uso:
    from gerador_base import GeradorBaseSintetica

    gerador = GeradorBaseSintetica(semente=42)
    df = gerador.gerar(quantidade=100)
    gerador.exportar_csv("dados/clientes_sinteticos.csv")
"""

import math
import os
import random
from typing import Optional

import pandas as pd

from utils import garantir_pasta, limitar_intervalo


# ============================================================
# Constantes do domínio de seguros
# ============================================================

# Mapeamento de código numérico para faixa de renda textual.
# O código ordinal (1-5) funciona como codificação numérica da variável
# categórica faixa_renda, preservando a ordem natural (1 = menor, 5 = maior).
# Esse tipo de codificação ordinal é adequado quando as categorias têm
# uma ordenação natural e significativa — o que ocorre com faixas de renda.
MAPA_FAIXA_RENDA: dict[int, str] = {
    1: "Até R$2.000",
    2: "R$2.001-R$5.000",
    3: "R$5.001-R$10.000",
    4: "R$10.001-R$20.000",
    5: "Acima de R$20.000",
}

# Mapeamento de histórico de crédito para pontuação numérica.
# Codificação ordinal com escala 1-4: "Ruim"=1, "Regular"=2, "Bom"=3, "Excelente"=4.
# A pontuação (credito_score) é mantida como coluna numérica no CSV
# para ser usada diretamente como variável independente no modelo.
MAPA_CREDITO_SCORE: dict[str, int] = {
    "Excelente": 4,
    "Bom": 3,
    "Regular": 2,
    "Ruim": 1,
}

# Índice de estabilidade profissional por vínculo (escala 0.0 a 1.0).
# Reflete a percepção de risco de crédito e de churn associada ao tipo
# de emprego: servidor público tem maior estabilidade (1.00), enquanto
# desempregado representa o maior risco (0.05).
# Utilizado no cálculo do histórico de crédito em _gerar_historico_credito().
ESTABILIDADE_VINCULO: dict[str, float] = {
    "Servidor Público": 1.00,  # Emprego vitalício, sem risco de demissão
    "Empregado CLT":    0.80,  # Proteção trabalhista, mas sujeito a demissão
    "Aposentado":       0.75,  # Renda fixa garantida, baixo risco
    "Empresário":       0.65,  # Renda variável, mas capacidade de gestão
    "Autônomo":         0.45,  # Renda irregular, maior incerteza
    "Estudante":        0.30,  # Sem renda regular, dependente de terceiros
    "Desempregado":     0.05,  # Sem renda, maior risco de inadimplência
}

# Influência de cada tipo de vínculo nas três variáveis-alvo.
# Estrutura da tupla: (delta_propensao, delta_permanencia_meses, delta_churn)
#
# Leitura dos valores:
#   delta_propensao:        pontos adicionados/removidos da propensão (escala 0-100)
#   delta_permanencia_meses: meses adicionados/removidos da permanência estimada
#   delta_churn:            pontos adicionados/removidos do risco de churn
#
# Exemplo: "Servidor Público" → propensão +12, permanência +24 meses, churn -20
# Isso reflete que servidores têm maior capacidade financeira (propensão),
# maior estabilidade de vínculo (permanência) e menor risco de cancelamento (churn).
INFLUENCIA_VINCULO: dict[str, tuple[float, float, float]] = {
    #                          propensão  permanência  churn
    "Servidor Público": ( 12.0,   24.0,  -20.0),  # Maior estabilidade possível
    "Empregado CLT":    (  8.0,   14.0,  -12.0),  # Estabilidade moderada-alta
    "Aposentado":       (  6.0,   15.0,  -10.0),  # Renda fixa, perfil conservador
    "Empresário":       (  7.0,    8.0,   -8.0),  # Renda variável, mas capacidade financeira
    "Autônomo":         (  2.0,    2.0,    5.0),  # Instabilidade eleva risco de churn
    "Estudante":        ( -5.0,   -8.0,   15.0),  # Baixa renda, pouca propensão
    "Desempregado":     (-20.0,  -15.0,   25.0),  # Menor propensão, maior churn
}

# Influência do estado civil nas três variáveis-alvo.
# Estrutura idêntica a INFLUENCIA_VINCULO: (propensão, permanência, churn).
#
# Casados e em união estável tendem a ter mais responsabilidades financeiras
# (filhos, imóvel, planos de vida conjuntos), o que aumenta a propensão
# de contratação de seguros de vida, residencial e familiar.
INFLUENCIA_ESTADO_CIVIL: dict[str, tuple[float, float, float]] = {
    #                     propensão  permanência  churn
    "Casado":        (10.0,   8.0,  -8.0),  # Maior responsabilidade, maior fidelização
    "União Estável": ( 8.0,   6.0,  -6.0),  # Similar ao casado, levemente menor
    "Divorciado":    ( 3.0,   2.0,   3.0),  # Responsabilidades parciais (ex: filhos)
    "Viúvo":         ( 2.0,   3.0,   2.0),  # Perfil conservador, mas menor propensão
    "Solteiro":      ( 0.0,   0.0,   5.0),  # Sem bônus de propensão; mais propenso a churn
}

# Limites dos alvos preditivos após aplicação do ruído.
# O clamping [5, 95] evita valores extremos (0 ou 100) que poderiam
# prejudicar o treinamento do modelo de regressão ao criar outliers artificiais.
# A faixa [5, 95] ainda permite ampla variação enquanto mantém realismo.
LIMITE_PROPENSAO_MIN: float = 5.0
LIMITE_PROPENSAO_MAX: float = 95.0
LIMITE_CHURN_MIN: float = 5.0
LIMITE_CHURN_MAX: float = 95.0
LIMITE_PERMANENCIA_MIN: float = 3.0    # Mínimo: 3 meses (cliente recém-chegado)
LIMITE_PERMANENCIA_MAX: float = 120.0  # Máximo: 10 anos de relacionamento

# Desvio-padrão do ruído gaussiano adicionado a cada variável-alvo.
# O ruído simula a variabilidade natural que existe em dados reais:
# dois clientes com perfis idênticos podem ter comportamentos distintos
# por fatores não observáveis (preferências, contexto de vida, etc.).
# Um desvio-padrão de 6-7 pontos é suficiente para criar sobreposição
# realista entre grupos sem apagar as tendências das regras de negócio.
RUIDO_PROPENSAO: float = 6.0
RUIDO_PERMANENCIA: float = 6.0
RUIDO_CHURN: float = 7.0


# ============================================================
# Classe principal
# ============================================================

class GeradorBaseSintetica:
    """
    Gerador de base sintética de clientes para análise preditiva de seguros.

    Cria um DataFrame pandas com registros de clientes fictícios cujos
    atributos respeitam relações probabilísticas coerentes com o domínio
    de seguros. A mesma semente aleatória sempre produz os mesmos dados,
    garantindo reprodutibilidade dos experimentos.

    DESIGN DECISION — Por que usar random.Random isolado?
        A instância `self._rng` é criada com `random.Random(semente)`,
        o que cria um gerador INDEPENDENTE do estado global do módulo random.
        Isso significa que outras partes do sistema que usem `random.random()`
        não afetarão a sequência de números gerados aqui — e vice-versa.
        Essa isolação é essencial para garantir reprodutibilidade mesmo
        quando o sistema executa múltiplas operações em paralelo.

    IMPORTANTE: Nenhuma biblioteca de Machine Learning é utilizada.
    Toda a geração é feita com o módulo `random` da biblioteca padrão,
    que implementa o algoritmo Mersenne Twister (MT19937).

    Atributos:
        semente (int): Semente aleatória para reprodutibilidade.
            O valor 42 é uma convenção histórica em ciência de dados
            que não tem significado especial — qualquer inteiro funciona.
        _rng (random.Random): Instância isolada do gerador aleatório.
            Reiniciada a cada chamada de gerar() para garantir que
            chamadas repetidas produzam sempre o mesmo resultado.
        _dados (Optional[pd.DataFrame]): DataFrame gerado mais recentemente,
            ou None se gerar() ainda não tiver sido chamado.

    Exemplo:
        gerador = GeradorBaseSintetica(semente=42)
        df = gerador.gerar(quantidade=100)
        print(df.head())
        gerador.exportar_csv("dados/clientes_sinteticos.csv")
    """

    def __init__(self, semente: int = 42) -> None:
        """
        Inicializa o gerador com a semente especificada.

        Parâmetros:
            semente (int): Semente aleatória para o gerador de números
                pseudo-aleatórios. O padrão (42) é uma convenção comum
                em ciência de dados, sem significado matemático especial.
                Qualquer inteiro pode ser usado como semente.

        Retorno:
            None
        """
        self.semente: int = semente
        # random.Random(semente) cria uma instância ISOLADA do Mersenne Twister.
        # Isolada significa: independente do estado global de `import random`.
        self._rng: random.Random = random.Random(semente)
        self._dados: Optional[pd.DataFrame] = None

    # ----------------------------------------------------------
    # Métodos públicos
    # ----------------------------------------------------------

    def gerar(self, quantidade: int = 100) -> pd.DataFrame:
        """
        Gera a base sintética com a quantidade especificada de clientes.

        Reinicia o gerador aleatório com a semente original antes de
        gerar os dados, garantindo que chamadas repetidas com os mesmos
        parâmetros produzam sempre o mesmo resultado.

        Parâmetros:
            quantidade (int): Número de clientes a gerar (padrão: 100).
                Recomendado mínimo de 50 para análises estatísticas.

        Retorno:
            pd.DataFrame: DataFrame com todos os atributos de cada cliente.

        Exceções:
            ValueError: Se 'quantidade' for menor que 10.

        Exemplo:
            df = gerador.gerar(100)
            print(f"Base gerada: {len(df)} clientes, {len(df.columns)} atributos.")
        """
        if quantidade < 10:
            raise ValueError(
                f"A quantidade mínima para geração é 10 clientes. "
                f"Recebido: {quantidade}. Recomendado: 100."
            )

        # Reiniciar o RNG com a semente para garantir reprodutibilidade
        self._rng = random.Random(self.semente)

        registros: list[dict] = []
        for id_cliente in range(1, quantidade + 1):
            cliente = self._gerar_cliente(id_cliente)
            registros.append(cliente)

        self._dados = pd.DataFrame(registros)
        return self._dados

    def exportar_csv(self, caminho: str) -> None:
        """
        Exporta a base gerada para um arquivo CSV.

        Utiliza encoding UTF-8 com BOM (utf-8-sig) para compatibilidade
        com Microsoft Excel no Windows, que requer o BOM para interpretar
        corretamente acentos e caracteres especiais.

        Parâmetros:
            caminho (str): Caminho completo do arquivo .csv de saída.
                A pasta pai será criada automaticamente se não existir.

        Retorno:
            None

        Exceções:
            ValueError: Se gerar() não tiver sido chamado antes.
            OSError: Se não for possível criar o arquivo por falta de permissão.

        Exemplo:
            gerador.exportar_csv("dados/clientes_sinteticos.csv")
        """
        if self._dados is None:
            raise ValueError(
                "Nenhuma base foi gerada. Execute gerar() antes de exportar_csv()."
            )

        pasta = os.path.dirname(caminho)
        if pasta:
            garantir_pasta(pasta)

        # utf-8-sig: adiciona BOM para compatibilidade com Excel no Windows
        self._dados.to_csv(caminho, index=False, encoding="utf-8-sig")

    def obter_dados(self) -> pd.DataFrame:
        """
        Retorna o DataFrame gerado mais recentemente.

        Retorno:
            pd.DataFrame: DataFrame com os dados gerados.

        Exceções:
            ValueError: Se gerar() não tiver sido chamado antes.
        """
        if self._dados is None:
            raise ValueError(
                "Nenhuma base foi gerada. Execute gerar() primeiro."
            )
        return self._dados

    def obter_resumo(self) -> dict:
        """
        Retorna um dicionário com estatísticas básicas da base gerada.

        Objetivo:
            Fornecer um resumo rápido sem depender do módulo estatistica.py,
            útil para validação imediata após a geração.

        Retorno:
            dict: Dicionário com quantidade de registros e médias dos alvos.

        Exceções:
            ValueError: Se gerar() não tiver sido chamado antes.
        """
        df = self.obter_dados()
        return {
            "quantidade_clientes": len(df),
            "propensao_media": round(df["propensao_contratacao"].mean(), 2),
            "permanencia_media": round(df["permanencia_estimada"].mean(), 2),
            "churn_medio": round(df["risco_churn"].mean(), 2),
            "percentual_com_seguro": round(df["possui_seguro"].mean() * 100, 1),
            "percentual_com_imovel": round(df["possui_imovel"].mean() * 100, 1),
            "percentual_com_veiculo": round(df["possui_veiculo"].mean() * 100, 1),
        }

    # ----------------------------------------------------------
    # Métodos privados — geração individual
    # ----------------------------------------------------------

    def _gerar_cliente(self, id_cliente: int) -> dict:
        """
        Gera um único registro de cliente com todas as variáveis coerentes.

        O método segue uma sequência lógica de dependências:
        1. Dados demográficos (idade, faixa etária)
        2. Dados socioeconômicos (renda, vínculo, tempo no emprego)
        3. Patrimônio (imóvel, veículo)
        4. Histórico de crédito
        5. Dados familiares (estado civil, filhos)
        6. Seguros
        7. Variáveis-alvo (propensão, permanência, churn)

        Parâmetros:
            id_cliente (int): Identificador sequencial do cliente (1-based).

        Retorno:
            dict: Dicionário com todos os campos do cliente.
        """
        # 1. Dados demográficos
        idade = self._gerar_idade()
        faixa_etaria = self._calcular_faixa_etaria(idade)

        # 2. Dados socioeconômicos
        renda_codigo, faixa_renda = self._gerar_renda(idade)
        vinculo = self._gerar_vinculo(idade, renda_codigo)
        tempo_emprego = self._gerar_tempo_emprego(idade, vinculo)

        # 3. Patrimônio (influenciado por renda e idade)
        possui_imovel = self._gerar_imovel(renda_codigo, idade)
        possui_veiculo = self._gerar_veiculo(renda_codigo, idade)

        # 4. Histórico de crédito (influenciado por renda e vínculo)
        historico_credito, credito_score = self._gerar_historico_credito(
            renda_codigo, vinculo
        )

        # 5. Dados familiares
        estado_civil = self._gerar_estado_civil(idade)
        quantidade_filhos = self._gerar_filhos(estado_civil, idade)
        faixa_etaria_filhos = self._gerar_faixa_etaria_filhos(
            quantidade_filhos, idade
        )

        # 6. Seguros (influenciados por vários fatores)
        possui_seguro, quantidade_seguros = self._gerar_seguros(
            renda_codigo, credito_score, estado_civil,
            quantidade_filhos, possui_imovel
        )

        # 7. Variáveis-alvo — calculadas com base em todos os atributos
        contexto: dict = {
            "idade": idade,
            "renda_codigo": renda_codigo,
            "vinculo": vinculo,
            "tempo_emprego": tempo_emprego,
            "possui_imovel": possui_imovel,
            "possui_veiculo": possui_veiculo,
            "credito_score": credito_score,
            "estado_civil": estado_civil,
            "quantidade_filhos": quantidade_filhos,
            "quantidade_seguros": quantidade_seguros,
        }

        propensao = self._calcular_propensao(contexto)
        permanencia = self._calcular_permanencia(contexto)
        churn = self._calcular_churn(contexto)

        return {
            "id_cliente": id_cliente,
            "idade": idade,
            "faixa_etaria": faixa_etaria,
            "faixa_renda": faixa_renda,
            "renda_codigo": renda_codigo,
            "vinculo_profissional": vinculo,
            "tempo_emprego": tempo_emprego,
            "possui_imovel": int(possui_imovel),
            "possui_veiculo": int(possui_veiculo),
            "historico_credito": historico_credito,
            "credito_score": credito_score,
            "estado_civil": estado_civil,
            "quantidade_filhos": quantidade_filhos,
            "faixa_etaria_filhos": faixa_etaria_filhos,
            "possui_seguro": int(possui_seguro),
            "quantidade_seguros_ativos": quantidade_seguros,
            "propensao_contratacao": propensao,
            "permanencia_estimada": permanencia,
            "risco_churn": churn,
        }

    def _gerar_idade(self) -> int:
        """
        Gera uma idade com distribuição realista para clientes de seguros.

        Utiliza distribuição triangular com moda em 38 anos, cobrindo
        a faixa de 18 a 75 anos. Essa distribuição concentra mais
        clientes no intervalo de 25-55 anos, que é o principal mercado
        de seguros (vida, automóvel, residencial).

        POR QUE DISTRIBUIÇÃO TRIANGULAR?
            A distribuição triangular é definida por três parâmetros:
            mínimo (18), máximo (75) e moda (38). Ela é mais simples
            que a distribuição normal, mas ainda gera uma concentração
            realista ao redor da moda. Alternativas como a distribuição
            normal truncada produziriam resultado similar, mas exigiriam
            numpy.stats, que não é permitido neste projeto.

        Retorno:
            int: Idade entre 18 e 75 anos (inclusive).
        """
        # triangular(low, high, mode) retorna float — arredondamos para int
        idade_raw = self._rng.triangular(18.0, 75.0, 38.0)
        # Garantia defensiva: max/min evitam extrapolações de arredondamento
        return max(18, min(75, round(idade_raw)))

    def _calcular_faixa_etaria(self, idade: int) -> str:
        """
        Retorna a faixa etária correspondente à idade informada.

        Parâmetros:
            idade (int): Idade do cliente (18-75).

        Retorno:
            str: Faixa etária no formato "X-Y" ou "66 ou mais".
        """
        if idade <= 25:
            return "18-25"
        elif idade <= 35:
            return "26-35"
        elif idade <= 45:
            return "36-45"
        elif idade <= 55:
            return "46-55"
        elif idade <= 65:
            return "56-65"
        else:
            return "66 ou mais"

    def _gerar_renda(self, idade: int) -> tuple[int, str]:
        """
        Gera a faixa de renda do cliente influenciada pela idade.

        Regra de negócio: em média, a renda cresce com a experiência
        profissional acumulada até os ~50 anos (pico de carreira),
        podendo reduzir após essa faixa devido a aposentadoria parcial
        ou redução de jornada. Essa curva reflete o padrão observado
        em dados de mercado de trabalho brasileiro.

        Parâmetros:
            idade (int): Idade do cliente.

        Retorno:
            tuple[int, str]: (código_numérico 1-5, descrição textual da faixa).
        """
        # Renda esperada em escala contínua 1.0-5.0, mapeada para os 5 níveis.
        # Os valores foram calibrados para refletir a curva de renda por idade:
        # jovens tendem a ganhar menos (1.4-1.9) e adultos em idade produtiva
        # ganham mais (até 3.1), com redução gradual após os 60 anos.
        if idade <= 22:
            renda_esperada = 1.4   # Maioria estudantes / primeiro emprego
        elif idade <= 30:
            renda_esperada = 1.9   # Início de carreira
        elif idade <= 40:
            renda_esperada = 2.7   # Consolidação profissional
        elif idade <= 50:
            renda_esperada = 3.1   # Pico de carreira
        elif idade <= 60:
            renda_esperada = 2.9   # Estabilidade, mas alguns já com redução
        else:
            renda_esperada = 2.4   # Aposentadoria pode reduzir renda total

        # O ruído gaussiano (desvio=0.75) cria a variabilidade individual:
        # dois clientes de 40 anos não terão necessariamente a mesma renda.
        # O arredondamento e o clamping mapeiam para os 5 códigos válidos.
        renda_raw = renda_esperada + self._rng.gauss(0.0, 0.75)
        renda_codigo = max(1, min(5, round(renda_raw)))

        return renda_codigo, MAPA_FAIXA_RENDA[renda_codigo]

    def _gerar_vinculo(self, idade: int, renda_codigo: int) -> str:
        """
        Gera o tipo de vínculo profissional com base na idade e renda.

        Os pesos de cada categoria foram calibrados para refletir
        aproximadamente a composição da força de trabalho brasileira
        por faixa etária, conforme dados do IBGE/PNAD:

        - Jovens (<22): predominância de estudantes (50%) e desempregados (20%),
          pois muitos ainda não ingressaram no mercado formal.
        - Adultos jovens (22-30): maioria empregada CLT (45%), início do
          ingresso no serviço público (10%) e empreendedorismo nascente (5%).
        - Adultos maduros (30-50): distribuição mais equilibrada entre CLT,
          servidor público, autônomo e empresário. Menor desemprego.
        - Pré-aposentadoria (50-62): aumento gradual de aposentados (13%)
          convivendo com trabalhadores ainda ativos.
        - Idosos (>62): maioria aposentados (58%), mas parte ainda trabalha
          como autônomo ou empresário.

        Parâmetros:
            idade (int): Idade do cliente.
            renda_codigo (int): Código numérico da faixa de renda (1-5).

        Retorno:
            str: Nome do vínculo profissional.
        """
        # Os pesos são relativos (não precisam somar 100).
        # random.choices() normaliza automaticamente antes de sortear.
        if idade < 22:
            opcoes = ["Estudante", "Empregado CLT", "Autônomo", "Desempregado"]
            pesos  = [50,           20,               10,          20]
        elif idade < 30:
            opcoes = ["Estudante", "Empregado CLT", "Autônomo", "Servidor Público", "Empresário", "Desempregado"]
            pesos  = [10,           45,               18,          10,                 5,             12]
        elif idade < 50:
            opcoes = ["Empregado CLT", "Servidor Público", "Autônomo", "Empresário", "Desempregado"]
            pesos  = [40,               22,                  20,         13,            5]
        elif idade < 62:
            opcoes = ["Empregado CLT", "Servidor Público", "Autônomo", "Empresário", "Aposentado", "Desempregado"]
            pesos  = [28,               20,                  20,         14,            13,            5]
        else:
            opcoes = ["Aposentado", "Empregado CLT", "Autônomo", "Servidor Público", "Empresário"]
            pesos  = [58,            14,               14,          9,                  5]

        # Ajuste contextual: renda muito baixa aumenta a chance de desemprego,
        # pois há correlação negativa entre renda e desemprego nos dados reais.
        if renda_codigo == 1 and "Desempregado" in opcoes:
            idx = opcoes.index("Desempregado")
            pesos[idx] += 15

        return self._rng.choices(opcoes, weights=pesos, k=1)[0]

    def _gerar_tempo_emprego(self, idade: int, vinculo: str) -> int:
        """
        Gera o tempo no emprego atual (em anos) coerente com o vínculo.

        "Tempo no emprego" refere-se ao tempo no EMPREGO ATUAL, não
        ao tempo total de experiência profissional.

        Regras de negócio:
        - Aposentado, Desempregado, Estudante: 0 anos (sem emprego ativo).
        - Servidor Público: tende a permanecer mais tempo no mesmo cargo
          devido à estabilidade do serviço público (proporção 0.60).
        - Empregado CLT e Autônomo: maior rotatividade, menor média.
        - Empresário: tempo moderado-alto, pois quem abre empresa tende
          a permanecer mais tempo que empregados CLT (proporção 0.50).

        Parâmetros:
            idade (int): Idade do cliente.
            vinculo (str): Tipo de vínculo profissional.

        Retorno:
            int: Anos no emprego atual (>= 0 e <= idade - 18).
        """
        # Sem emprego ativo: retorna 0 diretamente, sem cálculo adicional
        if vinculo in ("Aposentado", "Desempregado", "Estudante"):
            return 0

        # Limite máximo realista: ninguém pode trabalhar antes dos 18 anos
        anos_disponiveis = max(0, idade - 18)

        # A proporção representa "em média, qual fração dos anos disponíveis
        # o cliente passou no emprego atual".
        proporcao = {
            "Servidor Público": 0.60,  # Alta estabilidade, pouca rotatividade
            "Empregado CLT":    0.40,  # Rotatividade moderada no mercado formal
            "Empresário":       0.50,  # Quem abre empresa tende a manter
            "Autônomo":         0.38,  # Maior rotatividade / mudanças de área
        }.get(vinculo, 0.40)

        media = anos_disponiveis * proporcao
        # O desvio cresce proporcionalmente à média, com mínimo de 1 ano
        # para garantir variação mesmo em clientes jovens.
        desvio = max(1.0, media * 0.35)

        tempo_raw = self._rng.gauss(media, desvio)
        # Clamping: garante que o resultado fique em [0, anos_disponíveis]
        return max(0, min(anos_disponiveis, round(tempo_raw)))

    def _gerar_imovel(self, renda_codigo: int, idade: int) -> bool:
        """
        Determina se o cliente possui imóvel próprio.

        Regra de negócio: renda mais alta e maior idade aumentam
        significativamente a probabilidade de posse de imóvel, pois
        a aquisição de imóvel geralmente requer acúmulo de capital
        ao longo do tempo e capacidade de pagamento de financiamento.

        Parâmetros:
            renda_codigo (int): Código da faixa de renda (1-5).
            idade (int): Idade do cliente.

        Retorno:
            bool: True se o cliente possui imóvel.
        """
        # Probabilidades base por faixa de renda, derivadas de estimativas
        # de mercado: renda baixa → 8% de chance, renda muito alta → 85%.
        prob_base = {1: 0.08, 2: 0.22, 3: 0.45, 4: 0.65, 5: 0.85}[renda_codigo]

        # Bônus crescente com a idade: o denominador 225 faz o bônus
        # crescer linearmente de 0% (aos 25 anos) até 20% (aos 70 anos).
        # Reflete a acumulação de patrimônio ao longo da vida.
        bonus_idade = min(0.20, max(0.0, (idade - 25) / 225.0))

        prob = min(0.92, prob_base + bonus_idade)
        return self._rng.random() < prob

    def _gerar_veiculo(self, renda_codigo: int, idade: int) -> bool:
        """
        Determina se o cliente possui veículo próprio.

        Regra de negócio: renda mais alta aumenta a probabilidade de
        possuir veículo. O bônus por idade é menor que o de imóvel
        (15% vs 20%), pois veículos depreciam e são substituídos com
        mais frequência — a acumulação ao longo do tempo é menor.

        Parâmetros:
            renda_codigo (int): Código da faixa de renda (1-5).
            idade (int): Idade do cliente.

        Retorno:
            bool: True se o cliente possui veículo.
        """
        # Probabilidades base ligeiramente superiores às de imóvel,
        # pois veículos são mais acessíveis que imóveis.
        prob_base = {1: 0.12, 2: 0.30, 3: 0.55, 4: 0.75, 5: 0.90}[renda_codigo]

        # Bônus de até 15% por idade (menor que imóvel, pois veículos
        # são substituídos e não representam acumulação líquida da mesma forma).
        bonus_idade = min(0.15, max(0.0, (idade - 20) / 250.0))

        prob = min(0.93, prob_base + bonus_idade)
        return self._rng.random() < prob

    def _gerar_historico_credito(
        self, renda_codigo: int, vinculo: str
    ) -> tuple[str, int]:
        """
        Gera o histórico de crédito baseado em renda e estabilidade profissional.

        Regra de negócio: renda mais alta e maior estabilidade profissional
        aumentam a probabilidade de um histórico de crédito positivo.
        Um score combinado (0-1) determina qual distribuição de probabilidades
        é usada para sortear a categoria final.

        METODOLOGIA DO SCORE COMBINADO:
            score = (fator_renda × 0.5) + (fator_vínculo × 0.5)

            fator_renda   = (renda_codigo - 1) / 4  → normalizado para [0, 1]
            fator_vínculo = ESTABILIDADE_VINCULO[vinculo] → já em [0, 1]

            Peso igual (0.5 cada) reflete que renda e estabilidade são
            igualmente importantes para o histórico de crédito.

        Parâmetros:
            renda_codigo (int): Código da faixa de renda (1-5).
            vinculo (str): Tipo de vínculo profissional.

        Retorno:
            tuple[str, int]: (categoria textual, pontuação numérica 1-4).
        """
        # Normaliza renda_codigo para [0, 1]: código 1 → 0.0, código 5 → 1.0
        fator_renda = (renda_codigo - 1) / 4.0
        fator_vinculo = ESTABILIDADE_VINCULO.get(vinculo, 0.5)
        score_combinado = fator_renda * 0.5 + fator_vinculo * 0.5

        # Quatro faixas de score determinam qual perfil de distribuição usar.
        # Quanto maior o score, maior a chance de "Excelente" ou "Bom".
        # Os pesos não precisam somar 100 — são relativos entre si.
        if score_combinado >= 0.70:  # Perfil de alta renda e alta estabilidade
            opcoes = ["Excelente", "Bom", "Regular", "Ruim"]
            pesos  = [45,           35,     15,         5]
        elif score_combinado >= 0.50:  # Perfil intermediário-superior
            opcoes = ["Excelente", "Bom", "Regular", "Ruim"]
            pesos  = [20,           45,     25,         10]
        elif score_combinado >= 0.30:  # Perfil intermediário-inferior
            opcoes = ["Excelente", "Bom", "Regular", "Ruim"]
            pesos  = [5,            25,     45,         25]
        else:                          # Perfil de baixa renda e instabilidade
            opcoes = ["Excelente", "Bom", "Regular", "Ruim"]
            pesos  = [2,            10,     30,         58]

        historico = self._rng.choices(opcoes, weights=pesos, k=1)[0]
        return historico, MAPA_CREDITO_SCORE[historico]

    def _gerar_estado_civil(self, idade: int) -> str:
        """
        Gera o estado civil com distribuição coerente com a idade.

        Regra de negócio: jovens são majoritariamente solteiros;
        adultos entre 30-60 são majoritariamente casados; idosos
        têm maior chance de serem viúvos.

        Parâmetros:
            idade (int): Idade do cliente.

        Retorno:
            str: Estado civil do cliente.
        """
        opcoes = ["Solteiro", "Casado", "Divorciado", "Viúvo", "União Estável"]

        if idade < 22:
            pesos = [80, 4,  2, 0, 14]
        elif idade < 30:
            pesos = [52, 24, 5, 0, 19]
        elif idade < 45:
            pesos = [22, 52, 11, 2, 13]
        elif idade < 60:
            pesos = [12, 56, 16, 6, 10]
        else:
            pesos = [8,  50, 14, 22, 6]

        return self._rng.choices(opcoes, weights=pesos, k=1)[0]

    def _gerar_filhos(self, estado_civil: str, idade: int) -> int:
        """
        Gera a quantidade de filhos coerente com estado civil e idade.

        Regra de negócio: casados e pessoas em união estável têm
        maior probabilidade de ter filhos. Solteiros raramente têm filhos
        nesta modelagem (12%). Jovens abaixo de 25 têm probabilidade
        reduzida proporcionalmente, independentemente do estado civil.

        Parâmetros:
            estado_civil (str): Estado civil do cliente.
            idade (int): Idade do cliente.

        Retorno:
            int: Quantidade de filhos (>= 0).
        """
        # Probabilidade de ter PELO MENOS UM filho, por estado civil.
        # Divorciados e viúvos têm alta probabilidade pois geralmente
        # tiveram filhos durante a relação anterior.
        prob_filhos = {
            "Casado":        0.72,  # Alta responsabilidade familiar
            "União Estável": 0.60,  # Similar ao casado, levemente menor
            "Divorciado":    0.55,  # Provavelmente tem filhos do casamento anterior
            "Viúvo":         0.58,  # Idem ao divorciado
            "Solteiro":      0.12,  # Mais raro, mas possível
        }.get(estado_civil, 0.15)

        # Ajuste etário: jovens têm muito menos chance de já ter filhos.
        # Os fatores 0.25 e 0.55 são redutores aplicados sobre a probabilidade base.
        if idade < 25:
            prob_filhos *= 0.25   # Reduz para ~3% (casado jovem) a ~18% (casado adulto jovem)
        elif idade < 30:
            prob_filhos *= 0.55   # Reduz parcialmente

        if self._rng.random() > prob_filhos:
            return 0

        # O número máximo de filhos aumenta com a idade do pai/mãe,
        # refletindo que famílias mais velhas tiveram mais tempo para ter filhos.
        if idade < 30:
            max_filhos = 2
        elif idade < 45:
            max_filhos = 4
        else:
            max_filhos = 5

        # Pesos DECRESCENTES: range(max, 0, -1) gera [max, max-1, ..., 1]
        # Isso faz com que 1 filho seja o mais comum, 2 menos comum, etc.
        # Exemplo para max_filhos=4: pesos=[4, 3, 2, 1] → P(1)=40%, P(2)=30%, ...
        pesos = list(range(max_filhos, 0, -1))
        return self._rng.choices(range(1, max_filhos + 1), weights=pesos, k=1)[0]

    def _gerar_faixa_etaria_filhos(
        self, quantidade_filhos: int, idade_pai: int
    ) -> str:
        """
        Estima a faixa etária dos filhos com base na idade do pai/mãe.

        Regra de negócio: a faixa etária dos filhos é derivada
        indiretamente da idade do cliente. Pais mais jovens tendem
        a ter filhos pequenos; pais mais velhos, filhos adultos.

        Parâmetros:
            quantidade_filhos (int): Número de filhos do cliente.
            idade_pai (int): Idade do cliente (pai ou mãe).

        Retorno:
            str: Faixa etária dos filhos ou "Não aplicável".
        """
        if quantidade_filhos == 0:
            return "Não aplicável"

        opcoes = ["0-5 anos", "6-12 anos", "13-17 anos", "18+ anos", "Misto"]

        if idade_pai < 28:
            pesos = [70, 25, 4,  1,  0]
        elif idade_pai < 38:
            pesos = [30, 38, 18, 6,  8]
        elif idade_pai < 50:
            pesos = [10, 20, 30, 25, 15]
        elif idade_pai < 62:
            pesos = [2,  8,  20, 48, 22]
        else:
            pesos = [0,  2,  8,  72, 18]

        return self._rng.choices(opcoes, weights=pesos, k=1)[0]

    def _gerar_seguros(
        self,
        renda_codigo: int,
        credito_score: int,
        estado_civil: str,
        quantidade_filhos: int,
        possui_imovel: bool,
    ) -> tuple[bool, int]:
        """
        Determina se o cliente possui seguro e quantos seguros estão ativos.

        Regra de negócio: renda mais alta, crédito melhor, posse de imóvel,
        ser casado e ter filhos aumentam a probabilidade de contratar seguros.
        Clientes sem seguro têm obrigatoriamente 0 seguros ativos.

        Parâmetros:
            renda_codigo (int): Código da faixa de renda (1-5).
            credito_score (int): Pontuação de crédito (1-4).
            estado_civil (str): Estado civil do cliente.
            quantidade_filhos (int): Número de filhos.
            possui_imovel (bool): True se possui imóvel.

        Retorno:
            tuple[bool, int]: (possui_seguro, quantidade_seguros_ativos).
        """
        # Probabilidade base de possuir pelo menos um seguro.
        # Começa em 18% (probabilidade mínima para perfil de baixíssima renda)
        # e cresce com cada fator de atratividade do cliente.
        prob_seguro = 0.18

        # Cada nível de renda acima do mínimo adiciona 11 pontos percentuais.
        # renda_codigo=1 → +0%, renda_codigo=5 → +44%
        prob_seguro += (renda_codigo - 1) * 0.11

        # Crédito melhor indica maior capacidade e histórico de pagamento.
        # credito_score=1 → +0%, credito_score=4 → +15%
        prob_seguro += (credito_score - 1) * 0.05

        # Famílias com cônjuge têm mais necessidade de seguros coletivos
        # (seguro de vida, residencial) e maior capacidade financeira conjunta.
        if estado_civil in ("Casado", "União Estável"):
            prob_seguro += 0.10

        # Filhos aumentam a necessidade de seguro de vida e saúde.
        # O cap de 0.08 evita que famílias numerosas dominem o resultado.
        if quantidade_filhos > 0:
            prob_seguro += min(0.08, quantidade_filhos * 0.03)

        # Imóvel quase sempre acompanha seguro residencial obrigatório
        # em financiamentos imobiliários.
        if possui_imovel:
            prob_seguro += 0.10

        # Limite máximo de 95%: mesmo o cliente mais favorável
        # tem 5% de chance de não ter nenhum seguro ativo.
        prob_seguro = min(0.95, prob_seguro)

        if self._rng.random() > prob_seguro:
            return False, 0

        # QUANTIDADE DE SEGUROS ATIVOS:
        # O fator combina renda e crédito para calcular o máximo de seguros
        # que um cliente com esse perfil poderia ter.
        # renda=1, crédito=1 → fator=1.0 → max_seguros=1 (apenas 1 seguro)
        # renda=5, crédito=4 → fator=5.1 → max_seguros=5 (até 5 seguros)
        fator = 1 + (renda_codigo - 1) * 0.8 + (credito_score - 1) * 0.3
        max_seguros = min(5, max(1, round(fator)))

        # Distribuição decrescente: 1 seguro é mais comum que 5.
        # range(max_seguros, 0, -1) gera pesos [max, max-1, ..., 1].
        pesos = list(range(max_seguros, 0, -1))
        quantidade = self._rng.choices(
            range(1, max_seguros + 1), weights=pesos, k=1
        )[0]

        return True, quantidade

    # ----------------------------------------------------------
    # Métodos privados — cálculo das variáveis-alvo
    # ----------------------------------------------------------

    def _calcular_propensao(self, contexto: dict) -> float:
        """
        Calcula a pontuação de propensão à contratação (escala 0-100).

        METODOLOGIA — Modelo aditivo linear:
            Cada fator contribui com uma quantidade fixa de pontos,
            positiva ou negativa. A soma é inicializada em 40 (ponto médio
            levemente abaixo da média, pois fatores positivos são mais comuns).
            Ao final, ruído gaussiano simula variabilidade individual.

            Decomposição das contribuições máximas:
              Base:       +40
              Renda:      até +20 (4 níveis × 5 pts)
              Crédito:    até +15 (Excelente) ou -15 (Ruim)
              Vínculo:    até +12 (Servidor) ou -20 (Desempregado)
              Estado civil: até +10 (Casado)
              Filhos:     até +10 (3 ou mais filhos)
              Imóvel:     até  +8
              Veículo:    até  +5
              Seguros:    até +15 (5 seguros × 3 pts)
              Idade:      até  +8 (faixa 30-55 anos)
              Ruído (3σ): até ±18 (aproximadamente)

        Nota: Este valor é a VARIÁVEL-ALVO do Modelo 1 (propensão).
        Não é uma probabilidade estatisticamente calibrada (não vem de
        uma função logística, por exemplo). É um índice aditivo educacional.

        Parâmetros:
            contexto (dict): Dicionário com atributos do cliente gerados
                em _gerar_cliente(). Chaves: renda_codigo, credito_score,
                vinculo, estado_civil, quantidade_filhos, possui_imovel,
                possui_veiculo, quantidade_seguros, idade.

        Retorno:
            float: Pontuação de propensão entre 5.0 e 95.0 (1 casa decimal).
        """
        pontuacao = 40.0  # Ponto de partida: cliente sem nenhum fator favorável

        # Cada nível de renda acima do mínimo contribui com +5 pontos.
        # Renda código 1 → +0; código 5 → +20
        pontuacao += (contexto["renda_codigo"] - 1) * 5.0

        # Crédito excelente indica maior capacidade e intenção de pagamento.
        # O bonus é assimétrico: crédito ruim penaliza mais que crédito
        # excelente beneficia, refletindo o conservadorismo do setor.
        credito_bonus = {4: 15.0, 3: 8.0, 2: 0.0, 1: -15.0}
        pontuacao += credito_bonus.get(contexto["credito_score"], 0.0)

        # O índice [0] da tupla em INFLUENCIA_VINCULO é o delta de propensão.
        pontuacao += INFLUENCIA_VINCULO.get(contexto["vinculo"], (0.0, 0.0, 0.0))[0]

        # O índice [0] da tupla em INFLUENCIA_ESTADO_CIVIL é o delta de propensão.
        pontuacao += INFLUENCIA_ESTADO_CIVIL.get(
            contexto["estado_civil"], (0.0, 0.0, 0.0)
        )[0]

        # Filhos aumentam a necessidade de seguros de vida e saúde.
        # O cap de 10 pts evita que famílias muito numerosas dominem.
        if contexto["quantidade_filhos"] > 0:
            pontuacao += min(10.0, contexto["quantidade_filhos"] * 3.0)

        if contexto["possui_imovel"]:
            pontuacao += 8.0  # Imóvel → seguro residencial é provável
        if contexto["possui_veiculo"]:
            pontuacao += 5.0  # Veículo → seguro automotivo é provável

        # Cada seguro ativo indica que o cliente já tem relação com seguros,
        # aumentando a chance de contratar mais. Cap de +15 (5 seguros).
        pontuacao += min(15.0, contexto["quantidade_seguros"] * 3.0)

        # A faixa 30-55 anos é o "prime insurance age" no mercado brasileiro:
        # clientes com renda consolidada, família constituída e bens a proteger.
        idade = contexto["idade"]
        if 30 <= idade <= 55:
            pontuacao += 8.0
        elif 25 <= idade < 30:
            pontuacao += 4.0  # Início de formação de família/patrimônio
        elif 55 < idade <= 65:
            pontuacao += 3.0  # Ainda ativos, mas menos novos contratos

        # RUÍDO GAUSSIANO: simula variabilidade individual não observável.
        # Dois clientes com perfil idêntico podem ter propensões distintas
        # por razões não capturadas pelas variáveis (experiências pessoais,
        # indicação de amigos, campanhas de marketing, etc.).
        # Desvio-padrão de 6.0 pts → ~95% dos clientes variam ±12 pts.
        pontuacao += self._rng.gauss(0.0, RUIDO_PROPENSAO)

        # Clamping final: garante que o resultado esteja em [5, 95]
        return round(limitar_intervalo(pontuacao, LIMITE_PROPENSAO_MIN, LIMITE_PROPENSAO_MAX), 1)

    def _calcular_permanencia(self, contexto: dict) -> float:
        """
        Calcula o tempo estimado de permanência com a seguradora (em meses).

        METODOLOGIA — Modelo aditivo com base em 18 meses:
            A permanência começa em 18 meses (1,5 anos — tempo médio mínimo
            esperado para qualquer cliente com algum engajamento) e cresce
            conforme fatores de fidelização são adicionados.

            O principal driver é a QUANTIDADE DE SEGUROS ATIVOS (+10 meses
            por seguro), pois clientes com múltiplos seguros têm muito mais
            a perder ao cancelar (custos de reinstalação, carências, etc.).

            Contribuições máximas:
              Base:          +18
              Seguros (×10): até +50 (5 seguros)
              Crédito:       até +24 (Excelente) ou -12 (Ruim)
              Vínculo:       até +24 (Servidor) ou -15 (Desempregado)
              Imóvel:        até +12
              Estado civil:  até  +8 (Casado)
              Filhos:        até +10
              Renda:         até +16 (4 níveis × 4 meses)
              Ruído (3σ):    até ±18

        Nota: Usado como VARIÁVEL-ALVO no Modelo 2 (Permanência Estimada).

        Parâmetros:
            contexto (dict): Dicionário com atributos do cliente.

        Retorno:
            float: Permanência estimada em meses (3.0 a 120.0).
        """
        meses = 18.0  # Base: 1,5 anos — mínimo esperado para cliente engajado

        # PRINCIPAL DRIVER: cada seguro ativo aumenta o custo de saída
        # (switching cost), reduzindo a probabilidade de cancelamento.
        meses += contexto["quantidade_seguros"] * 10.0

        # Crédito excelente indica compromisso financeiro de longo prazo.
        # A penalidade por crédito ruim é menor que o bônus por crédito
        # excelente, pois mesmo clientes com crédito ruim podem permanecer
        # se tiverem muitos seguros ativos.
        credito_bonus = {4: 24.0, 3: 12.0, 2: 0.0, 1: -12.0}
        meses += credito_bonus.get(contexto["credito_score"], 0.0)

        # O índice [1] da tupla em INFLUENCIA_VINCULO é o delta de permanência.
        meses += INFLUENCIA_VINCULO.get(contexto["vinculo"], (0.0, 0.0, 0.0))[1]

        # Imóvel financiado quase sempre exige seguro residencial vinculado,
        # o que cria um "lock-in" de pelo menos a duração do financiamento.
        if contexto["possui_imovel"]:
            meses += 12.0

        # O índice [1] da tupla em INFLUENCIA_ESTADO_CIVIL é o delta de permanência.
        meses += INFLUENCIA_ESTADO_CIVIL.get(
            contexto["estado_civil"], (0.0, 0.0, 0.0)
        )[1]

        # Filhos aumentam o compromisso com seguros de longo prazo (vida, saúde).
        if contexto["quantidade_filhos"] > 0:
            meses += min(10.0, contexto["quantidade_filhos"] * 3.0)

        # Renda mais alta permite manter os pagamentos mesmo em adversidades.
        meses += (contexto["renda_codigo"] - 1) * 4.0

        # Ruído gaussiano para variabilidade individual (desvio = 6 meses).
        meses += self._rng.gauss(0.0, RUIDO_PERMANENCIA)

        return round(limitar_intervalo(meses, LIMITE_PERMANENCIA_MIN, LIMITE_PERMANENCIA_MAX), 1)

    def _calcular_churn(self, contexto: dict) -> float:
        """
        Calcula a pontuação de risco de churn (cancelamento), escala 0-100.

        METODOLOGIA — Modelo aditivo com base em 55 pontos:
            O churn parte de 55 (levemente acima da média de 50), refletindo
            que sem fatores de fidelização, a probabilidade de cancelamento
            é ligeiramente maior que 50%. Fatores de fidelização REDUZEM
            a pontuação; fatores de risco a AUMENTAM.

            RELAÇÃO INVERSA COM PERMANÊNCIA:
            Churn e permanência são conceitualmente opostos, mas não são
            simplesmente complementares (churn ≠ 100 - permanência normalizada).
            Ambos medem aspectos distintos: permanência mede tempo de vínculo,
            churn mede a probabilidade de cancelamento a qualquer momento.

            Contribuições máximas de REDUÇÃO do churn:
              Seguros (×-8):  até -40 (5 seguros)
              Crédito:        até -25 (Excelente)
              Vínculo:        até -20 (Servidor Público)
              Renda (×-5):    até -20 (4 níveis)
              Imóvel:         até -10
              Estado civil:   até  -8 (Casado)
              Filhos (×-2):   até  -8 (4+ filhos)

        Nota: Pontuação mais alta = MAIOR risco de cancelamento.
        Usado como VARIÁVEL-ALVO no Modelo 3 (Risco de Churn).

        Parâmetros:
            contexto (dict): Dicionário com atributos do cliente.

        Retorno:
            float: Pontuação de churn entre 5.0 e 95.0 (1 casa decimal).
        """
        pontuacao = 55.0  # Base: risco levemente acima do ponto neutro (50)

        # Seguros ativos: fator de fidelização mais forte.
        # Cada seguro adicional reduz significativamente o risco de saída.
        # 5 seguros → -40 pontos (de 55 para 15, antes dos outros fatores).
        pontuacao -= contexto["quantidade_seguros"] * 8.0

        # Crédito ruim pode indicar dificuldades financeiras que levam
        # ao cancelamento por inadimplência. Crédito excelente indica
        # compromisso financeiro estável.
        credito_bonus = {4: -25.0, 3: -12.0, 2: 0.0, 1: 20.0}
        pontuacao += credito_bonus.get(contexto["credito_score"], 0.0)

        # O índice [2] da tupla em INFLUENCIA_VINCULO é o delta de churn.
        # Desemprego aumenta drasticamente o churn (+25), pois a perda de
        # renda leva ao cancelamento de seguros por necessidade financeira.
        pontuacao += INFLUENCIA_VINCULO.get(contexto["vinculo"], (0.0, 0.0, 0.0))[2]

        # Renda mais alta dá capacidade de manter os pagamentos mesmo em
        # períodos de dificuldade. Cada nível de renda reduz 5 pts (máx: -20).
        pontuacao -= (contexto["renda_codigo"] - 1) * 5.0

        # Imóvel financiado com seguro vinculado cria obrigação contratual
        # que torna o cancelamento mais custoso.
        if contexto["possui_imovel"]:
            pontuacao -= 10.0

        # O índice [2] da tupla em INFLUENCIA_ESTADO_CIVIL é o delta de churn.
        pontuacao += INFLUENCIA_ESTADO_CIVIL.get(
            contexto["estado_civil"], (0.0, 0.0, 0.0)
        )[2]

        # Filhos aumentam o compromisso de manter seguros de proteção familiar.
        # O cap de -8 evita que famílias muito numerosas dominem o resultado.
        if contexto["quantidade_filhos"] > 0:
            pontuacao -= min(8.0, contexto["quantidade_filhos"] * 2.0)

        # Ruído gaussiano com desvio ligeiramente maior que propensão (7 vs 6)
        # pois o comportamento de cancelamento tem mais variabilidade
        # individual (impulsos, eventos de vida, concorrência, etc.).
        pontuacao += self._rng.gauss(0.0, RUIDO_CHURN)

        return round(limitar_intervalo(pontuacao, LIMITE_CHURN_MIN, LIMITE_CHURN_MAX), 1)
