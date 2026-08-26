"""
threshold_optimizer.py
=======================
Implementa a rotina de AJUSTE DINÂMICO DO THRESHOLD DE DECISÃO,
simulando cenários operacionais e financeiros reais de uma planta fabril.

CONTEXTO DE NEGÓCIO (por que o threshold=0.5 é arbitrário)
------------------------------------------------------------
Por padrão, todo classificador binário usa threshold = 0.5 (se
probabilidade prevista >= 0.5, classifica como "falha"). Mas esse valor
não tem nenhum significado financeiro - é só o ponto-médio matemático.

Numa planta fabril real, os quatro tipos de resultado da matriz de
confusão têm CUSTOS MUITO DIFERENTES:

    TP (acertou a falha)      -> custo de uma parada PROGRAMADA/preventiva
                                  para manutenção. Custo baixo/moderado.
    TN (acertou operacional)  -> nenhum custo extra (operação normal).
    FP (falso alarme)         -> custo de uma inspeção/parada
                                  DESNECESSÁRIA. Custo moderado (perda de
                                  produtividade + mão de obra da equipe
                                  de manutenção).
    FN (não detectou a falha) -> PIOR CENÁRIO: parada NÃO PLANEJADA da
                                  linha, possível dano ao equipamento ou
                                  acidente. Custo altíssimo.

Ou seja: mover o threshold para BAIXO deixa o modelo mais "sensível"
(detecta mais falhas reais, mas gera mais falsos alarmes). Mover para
CIMA deixa o modelo mais "conservador" (menos falsos alarmes, mas
arrisca deixar falhas passarem).

O objetivo desta rotina é encontrar o threshold que MINIMIZA O CUSTO
TOTAL ESPERADO, não o que maximiza uma métrica estatística isolada.

    Custo Total(threshold) = TP*custo_TP + TN*custo_TN
                            + FP*custo_FP + FN*custo_FN
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from metrics import matriz_confusao_manual, calcular_metricas


@dataclass
class CustosOperacionais:
    """
    Valores em Reais (R$), representativos de uma planta fabril de
    médio porte. Podem/devem ser ajustados para o cenário real do
    aluno no relatório final.
    """
    custo_tp: float = 2_500.0     # manutenção preventiva programada
    custo_tn: float = 0.0         # operação normal, sem custo extra
    custo_fp: float = 800.0       # inspeção desnecessária (falso alarme)
    custo_fn: float = 60_000.0    # parada não planejada / acidente / dano


@dataclass
class PontoCusto:
    threshold: float
    tp: int
    tn: int
    fp: int
    fn: int
    custo_total: float
    precisao: float
    recall: float


def simular_custo_por_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    custos: CustosOperacionais = None,
    thresholds: np.ndarray = None,
) -> pd.DataFrame:
    """
    Varre uma faixa de thresholds e calcula o custo financeiro total
    esperado para cada um, junto com precisão e recall correspondentes.

    Parameters
    ----------
    y_true : array
        Rótulos reais do conjunto de TESTE (nunca visto no treino).
    y_proba : array
        Probabilidades previstas pelo modelo para a classe 1 (falha).
    custos : CustosOperacionais
        Estrutura de custo de cada tipo de decisão (R$).
    thresholds : array, opcional
        Grade de thresholds a testar. Padrão: 0.01 a 0.99, passo 0.01.

    Returns
    -------
    pd.DataFrame
        Uma linha por threshold testado, com TP/TN/FP/FN, custo total,
        precisão e recall.
    """
    if custos is None:
        custos = CustosOperacionais()
    if thresholds is None:
        thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)

    linhas = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        tp, tn, fp, fn = matriz_confusao_manual(y_true, y_pred)

        custo_total = (
            tp * custos.custo_tp
            + tn * custos.custo_tn
            + fp * custos.custo_fp
            + fn * custos.custo_fn
        )

        precisao = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        linhas.append({
            "threshold": t, "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "custo_total": custo_total, "precisao": precisao, "recall": recall,
        })

    return pd.DataFrame(linhas)


def encontrar_threshold_otimo(df_custos: pd.DataFrame) -> PontoCusto:
    """Retorna a linha (threshold) de MENOR custo total esperado."""
    linha = df_custos.loc[df_custos["custo_total"].idxmin()]
    return PontoCusto(
        threshold=float(linha["threshold"]),
        tp=int(linha["TP"]), tn=int(linha["TN"]),
        fp=int(linha["FP"]), fn=int(linha["FN"]),
        custo_total=float(linha["custo_total"]),
        precisao=float(linha["precisao"]), recall=float(linha["recall"]),
    )


def comparar_com_threshold_padrao(
    df_custos: pd.DataFrame,
    threshold_padrao: float = 0.5,
) -> dict:
    """
    Compara o custo no threshold ótimo (menor custo) com o custo no
    threshold padrão (0.5), calculando a ECONOMIA em R$ gerada.
    """
    otimo = encontrar_threshold_otimo(df_custos)

    linha_padrao = df_custos.iloc[
        (df_custos["threshold"] - threshold_padrao).abs().argsort()[:1]
    ].iloc[0]

    custo_padrao = float(linha_padrao["custo_total"])
    economia = custo_padrao - otimo.custo_total
    economia_pct = (economia / custo_padrao * 100) if custo_padrao > 0 else 0.0

    return {
        "threshold_padrao": float(linha_padrao["threshold"]),
        "custo_padrao": custo_padrao,
        "threshold_otimo": otimo.threshold,
        "custo_otimo": otimo.custo_total,
        "economia_reais": economia,
        "economia_percentual": economia_pct,
        "detalhes_otimo": otimo,
    }


if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from data_generator import gerar_dados_sensores
    from preprocessing import isolar_e_preprocessar
    from train import treinar_modelo, prever_probabilidades

    df = gerar_dados_sensores()
    dados = isolar_e_preprocessar(df)
    modelo = treinar_modelo(dados.X_train, dados.y_train)
    y_proba = prever_probabilidades(modelo, dados.X_test)

    custos = CustosOperacionais()
    df_custos = simular_custo_por_threshold(dados.y_test, y_proba, custos)

    comparacao = comparar_com_threshold_padrao(df_custos, threshold_padrao=0.5)

    print("=== Comparação Threshold Padrão vs. Threshold Ótimo ===")
    print(f"Threshold padrão (0.50) -> Custo total: "
          f"R$ {comparacao['custo_padrao']:,.2f}")
    print(f"Threshold ótimo ({comparacao['threshold_otimo']:.2f}) -> Custo total: "
          f"R$ {comparacao['custo_otimo']:,.2f}")
    print(f"\nECONOMIA GERADA: R$ {comparacao['economia_reais']:,.2f} "
          f"({comparacao['economia_percentual']:.1f}% de redução de custo)")

    print("\nDetalhes do ponto ótimo:")
    otimo = comparacao["detalhes_otimo"]
    print(f"  TP={otimo.tp}  TN={otimo.tn}  FP={otimo.fp}  FN={otimo.fn}")
    print(f"  Precisão={otimo.precisao:.3f}  Recall={otimo.recall:.3f}")
