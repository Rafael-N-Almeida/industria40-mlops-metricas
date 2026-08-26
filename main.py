"""
main.py
=======
Orquestra o pipeline completo de MLOps / Engenharia de Dados do trabalho:

    1. Geração de dados sintéticos de sensores (99,5% vs 0,5%)
    2. Isolamento treino/teste ANTES do pré-processamento (anti-leakage)
    3. Treinamento do modelo
    4. Cálculo e comparação de todas as métricas exigidas
       (Acurácia, Matriz de Confusão, Precisão, Recall, F1/F2/F0.5, AUC-ROC)
    5. Ajuste dinâmico de threshold com simulação financeira
    6. Geração dos gráficos (Curva ROC e Custo vs. Threshold)
    7. Exportação de todos os resultados numéricos em CSV, para uso
       posterior na etapa de documentação/relatório em PDF.

Rodar com:  python main.py
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # backend sem tela, para salvar PNG direto em servidor
import matplotlib.pyplot as plt

from data_generator import gerar_dados_sensores
from preprocessing import isolar_e_preprocessar
from train import treinar_modelo, prever_probabilidades
from metrics import calcular_metricas, validar_contra_sklearn, obter_curva_roc
from threshold_optimizer import (
    CustosOperacionais,
    simular_custo_por_threshold,
    comparar_com_threshold_padrao,
)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


def secao(titulo: str):
    print("\n" + "=" * 70)
    print(titulo)
    print("=" * 70)


def main():
    # -----------------------------------------------------------------
    # ETAPA 1: Geração dos dados sintéticos
    # -----------------------------------------------------------------
    secao("ETAPA 1 - Geração de dados sintéticos de sensores industriais")
    df = gerar_dados_sensores(n_amostras=50_000, taxa_falha=0.005)
    df.to_csv(os.path.join(DATA_DIR, "sensores_industriais_raw.csv"), index=False)
    print(f"Dataset gerado: {df.shape[0]} amostras, {df.shape[1]} colunas")
    print("Distribuição de classes:")
    print(df["falha"].value_counts(normalize=True).mul(100).round(3).astype(str) + "%")

    # -----------------------------------------------------------------
    # ETAPA 2: Isolamento treino/teste + pré-processamento sem leakage
    # -----------------------------------------------------------------
    secao("ETAPA 2 - Isolamento treino/teste (prevenção de Data Leakage)")
    dados = isolar_e_preprocessar(df, test_size=0.30, random_state=42)
    print(f"Treino: {dados.X_train.shape[0]} amostras "
          f"({dados.y_train.mean():.3%} de falhas)")
    print(f"Teste : {dados.X_test.shape[0]} amostras "
          f"({dados.y_test.mean():.3%} de falhas)")
    print("Scaler ajustado (fit) SOMENTE com dados de treino.")

    # -----------------------------------------------------------------
    # ETAPA 3: Treinamento
    # -----------------------------------------------------------------
    secao("ETAPA 3 - Treinamento do modelo (RandomForest balanceado)")
    modelo = treinar_modelo(dados.X_train, dados.y_train)
    y_proba = prever_probabilidades(modelo, dados.X_test)
    print("Modelo treinado com sucesso.")

    # -----------------------------------------------------------------
    # ETAPA 4: Métricas de classificação (múltiplos thresholds de referência)
    # -----------------------------------------------------------------
    secao("ETAPA 4 - Métricas de classificação")
    thresholds_referencia = [0.10, 0.24, 0.30, 0.50, 0.70, 0.90]
    linhas_metricas = []
    for t in thresholds_referencia:
        r = calcular_metricas(dados.y_test, y_proba, threshold=t)
        linhas_metricas.append(r.resumo_dict())
    df_metricas = pd.DataFrame(linhas_metricas)
    print(df_metricas.to_string(index=False))
    df_metricas.to_csv(os.path.join(OUTPUT_DIR, "tabela_metricas_por_threshold.csv"), index=False)

    print("\nValidação (implementação manual vs. scikit-learn) em threshold=0.5:")
    comparacao = validar_contra_sklearn(dados.y_test, y_proba, threshold=0.5)
    for metrica, valores in comparacao.items():
        print(f"  {metrica:10s} manual={valores['manual']:.4f}  "
              f"sklearn={valores['sklearn']:.4f}  diff={valores['diferenca']}")

    # -----------------------------------------------------------------
    # ETAPA 5: Ajuste dinâmico de threshold (simulação financeira)
    # -----------------------------------------------------------------
    secao("ETAPA 5 - Ajuste dinâmico de threshold (análise financeira)")
    custos = CustosOperacionais()
    print(f"Custos operacionais definidos (R$): "
          f"TP={custos.custo_tp}  TN={custos.custo_tn}  "
          f"FP={custos.custo_fp}  FN={custos.custo_fn}")

    df_custos = simular_custo_por_threshold(dados.y_test, y_proba, custos)
    df_custos.to_csv(os.path.join(OUTPUT_DIR, "custo_por_threshold.csv"), index=False)

    comparacao_custo = comparar_com_threshold_padrao(df_custos, threshold_padrao=0.5)
    print(f"\nThreshold padrão (0.50): custo total = "
          f"R$ {comparacao_custo['custo_padrao']:,.2f}")
    print(f"Threshold ótimo ({comparacao_custo['threshold_otimo']:.2f}): custo total = "
          f"R$ {comparacao_custo['custo_otimo']:,.2f}")
    print(f"ECONOMIA: R$ {comparacao_custo['economia_reais']:,.2f} "
          f"({comparacao_custo['economia_percentual']:.1f}%)")

    # -----------------------------------------------------------------
    # ETAPA 6: Gráficos
    # -----------------------------------------------------------------
    secao("ETAPA 6 - Geração de gráficos")

    # --- Gráfico 1: Custo Total vs. Threshold ---
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(df_custos["threshold"], df_custos["custo_total"], color="#1f77b4", lw=2)
    ax.axvline(comparacao_custo["threshold_otimo"], color="green", ls="--",
               label=f"Threshold ótimo = {comparacao_custo['threshold_otimo']:.2f}")
    ax.axvline(0.5, color="red", ls="--", label="Threshold padrão = 0.50")
    ax.scatter([comparacao_custo["threshold_otimo"]], [comparacao_custo["custo_otimo"]],
               color="green", zorder=5, s=60)
    ax.set_xlabel("Threshold de decisão")
    ax.set_ylabel("Custo Total Esperado (R$)")
    ax.set_title("Análise Financeira: Custo Total vs. Threshold de Decisão")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    caminho_custo = os.path.join(OUTPUT_DIR, "grafico_custo_vs_threshold.png")
    fig.savefig(caminho_custo, dpi=150)
    plt.close(fig)
    print(f"Salvo: {caminho_custo}")

    # --- Gráfico 2: Curva ROC ---
    fpr, tpr, _ = obter_curva_roc(dados.y_test, y_proba)
    auc = calcular_metricas(dados.y_test, y_proba, threshold=0.5).auc_roc
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot(fpr, tpr, color="#d62728", lw=2, label=f"Curva ROC (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", ls="--", label="Classificador aleatório")
    ax.set_xlabel("Taxa de Falso Positivo (FPR)")
    ax.set_ylabel("Taxa de Verdadeiro Positivo (Recall/TPR)")
    ax.set_title("Curva ROC - Detecção de Falha em Sensores")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    caminho_roc = os.path.join(OUTPUT_DIR, "grafico_curva_roc.png")
    fig.savefig(caminho_roc, dpi=150)
    plt.close(fig)
    print(f"Salvo: {caminho_roc}")

    # --- Gráfico 3: Precisão e Recall vs. Threshold (apoio à análise) ---
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(df_custos["threshold"], df_custos["precisao"], label="Precisão", lw=2)
    ax.plot(df_custos["threshold"], df_custos["recall"], label="Recall", lw=2)
    ax.axvline(comparacao_custo["threshold_otimo"], color="green", ls="--", alpha=0.6,
               label=f"Threshold ótimo = {comparacao_custo['threshold_otimo']:.2f}")
    ax.set_xlabel("Threshold de decisão")
    ax.set_ylabel("Valor da métrica")
    ax.set_title("Precisão vs. Recall em função do Threshold")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    caminho_pr = os.path.join(OUTPUT_DIR, "grafico_precisao_recall_vs_threshold.png")
    fig.savefig(caminho_pr, dpi=150)
    plt.close(fig)
    print(f"Salvo: {caminho_pr}")

    # -----------------------------------------------------------------
    # ETAPA 7: Exporta resumo final consolidado
    # -----------------------------------------------------------------
    secao("ETAPA 7 - Resumo final consolidado")
    resumo = {
        "n_amostras_total": len(df),
        "taxa_falha_percentual": round(df["falha"].mean() * 100, 4),
        "n_treino": int(dados.X_train.shape[0]),
        "n_teste": int(dados.X_test.shape[0]),
        "auc_roc": round(auc, 4),
        "threshold_padrao": 0.5,
        "custo_threshold_padrao_reais": round(comparacao_custo["custo_padrao"], 2),
        "threshold_otimo": comparacao_custo["threshold_otimo"],
        "custo_threshold_otimo_reais": round(comparacao_custo["custo_otimo"], 2),
        "economia_reais": round(comparacao_custo["economia_reais"], 2),
        "economia_percentual": round(comparacao_custo["economia_percentual"], 2),
    }
    df_resumo = pd.DataFrame([resumo])
    df_resumo.to_csv(os.path.join(OUTPUT_DIR, "resumo_final.csv"), index=False)
    print(df_resumo.T.rename(columns={0: "valor"}).to_string())
    print(f"\nTodos os arquivos de saída estão em: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
