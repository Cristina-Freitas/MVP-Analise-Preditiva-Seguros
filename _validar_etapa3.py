# -*- coding: utf-8 -*-
"""Script de validação da Etapa 3 — executa em modo de demonstração."""
import sys
import os

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

from gerador_base import GeradorBaseSintetica

g = GeradorBaseSintetica(semente=42)
df = g.gerar(100)

csv_path = os.path.join(BASE, "dados", "clientes_sinteticos.csv")
g.exportar_csv(csv_path)

resumo = g.obter_resumo()
print("[OK] Base gerada e exportada com sucesso.")
print("     Arquivo: " + csv_path)
print("     Clientes:          " + str(resumo["quantidade_clientes"]))
print("     Propensao media:   " + str(resumo["propensao_media"]))
print("     Permanencia media: " + str(resumo["permanencia_media"]) + " meses")
print("     Churn medio:       " + str(resumo["churn_medio"]))
print("     Com seguro:        " + str(resumo["percentual_com_seguro"]) + "%")
print("     Com imovel:        " + str(resumo["percentual_com_imovel"]) + "%")
print("     Com veiculo:       " + str(resumo["percentual_com_veiculo"]) + "%")
print()
print("[INFO] Primeiros 5 registros (colunas principais):")
cols = ["id_cliente","idade","faixa_etaria","faixa_renda","vinculo_profissional",
        "historico_credito","propensao_contratacao","permanencia_estimada","risco_churn"]
print(df[cols].head().to_string(index=False))
print()
print("[INFO] Distribuicao por faixa de renda:")
print(df["faixa_renda"].value_counts().to_string())
print()
print("[INFO] Distribuicao por historico de credito:")
print(df["historico_credito"].value_counts().to_string())
print()
print("[OK] Validacao da Etapa 3 concluida com sucesso.")
