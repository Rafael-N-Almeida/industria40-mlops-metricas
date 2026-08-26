"""
metrics.py
==========
Implementa e explica matematicamente as métricas de avaliação de
classificação, com foco no cenário de classes extremamente
desbalanceadas (0,5% de falha).

Para cada métrica, implementamos a fórmula manualmente (a partir da
matriz de confusão) E também mostramos o equivalente via scikit-learn,
para fins de comparação/validação.

DEFINIÇÕES A PARTIR DA MATRIZ DE CONFUSÃO
------------------------------------------
    TP (True Positive)  = previu FALHA e realmente ERA falha
    TN (True Negative)  = previu OPERACIONAL e realmente ERA operacional
    FP (False Positive) = previu FALHA mas NÃO era falha (falso alarme)
    FN (False Negative) = previu OPERACIONAL mas ERA falha (falha não detectada)

FÓRMULAS
--------
    Acurácia   = (TP + TN) / (TP + TN + FP + FN)
    Precisão   = TP / (TP + FP)                    "das que eu apontei como
                                                     falha, quantas eram de fato?"
    Recall     = TP / (TP + FN)                    "das falhas reais, quantas
                                                     eu consegui detectar?"
    Fβ-Score   = (1 + β²) * (Precisão * Recall) /
                 (β² * Precisão + Recall)

        - F1  (β=1)  : equilíbrio igual entre Precisão e Recall
        - F2  (β=2)  : dá MAIS peso ao Recall (prioriza não deixar passar
                       falhas -> cenário industrial crítico, pois um FN
                       pode causar acidente/parada não planejada)
        - F0.5(β=0.5): dá MAIS peso à Precisão (prioriza evitar falsos
                       alarmes -> cenário onde cada inspeção é cara)

    AUC-ROC: área sob a curva ROC (Taxa de Verdadeiro Positivo/Recall
             no eixo Y vs. Taxa de Falso Positivo no eixo X, variando o
             threshold de 0 a 1). Mede a capacidade do modelo de
             SEPARAR as classes, independente do threshold escolhido.

POR QUE A ACURÁCIA É UMA "ARMADILHA" AQUI
------------------------------------------
Com 99,5% de dados operacionais, um modelo preguiçoso que SEMPRE prevê
"Operacional" (nunca detecta nenhuma falha) atinge 99,5% de acurácia,
mas tem Recall = 0% -> é um modelo completamente inútil e perigoso.
"""

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    fbeta_score,
    roc_auc_score,
    roc_curve,
)


@dataclass
class ResultadoMetricas:
    threshold: float
    tp: int
    tn: int
    fp: int
    fn: int
    acuracia: float
    precisao: float
    recall: float
    f1: float
    f2: float
    f0_5: float
    auc_roc: float = field(default=None)

    def resumo_dict(self) -> dict:
        return {
            "threshold": round(self.threshold, 3),
            "TP": self.tp, "TN": self.tn, "FP": self.fp, "FN": self.fn,
            "Acuracia": round(self.acuracia, 4),
            "Precisao": round(self.precisao, 4),
            "Recall": round(self.recall, 4),
            "F1": round(self.f1, 4),
            "F2": round(self.f2, 4),
            "F0.5": round(self.f0_5, 4),
            "AUC-ROC": round(self.auc_roc, 4) if self.auc_roc is not None else None,
        }


# ---------------------------------------------------------------------
# Implementações MANUAIS (a partir da matriz de confusão), para deixar
# explícita a matemática por trás de cada métrica.
# ---------------------------------------------------------------------

def matriz_confusao_manual(y_true: np.ndarray, y_pred: np.ndarray):
    """Calcula TP, TN, FP, FN manualmente (sem sklearn), célula a célula."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, tn, fp, fn


def acuracia_manual(tp, tn, fp, fn) -> float:
    total = tp + tn + fp + fn
    return (tp + tn) / total if total > 0 else 0.0


def precisao_manual(tp, fp) -> float:
    denom = tp + fp
    return tp / denom if denom > 0 else 0.0


def recall_manual(tp, fn) -> float:
    denom = tp + fn
    return tp / denom if denom > 0 else 0.0


def fbeta_manual(precisao: float, recall: float, beta: float) -> float:
    denom = (beta ** 2 * precisao) + recall
    if denom == 0:
        return 0.0
    return (1 + beta ** 2) * (precisao * recall) / denom


def calcular_metricas(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
    incluir_auc: bool = True,
) -> ResultadoMetricas:
    """
    Calcula o pacote completo de métricas para um dado threshold de decisão,
    usando as fórmulas manuais acima (validadas contra sklearn nos testes).

    Parameters
    ----------
    y_true : array
        Rótulos reais (0 = operacional, 1 = falha).
    y_proba : array
        Probabilidades previstas pelo modelo para a classe 1 (falha).
    threshold : float
        Ponto de corte de decisão: y_pred = 1 se y_proba >= threshold.
    incluir_auc : bool
        Se True, calcula também a AUC-ROC (não depende do threshold).
    """
    y_pred = (y_proba >= threshold).astype(int)

    tp, tn, fp, fn = matriz_confusao_manual(y_true, y_pred)

    acc = acuracia_manual(tp, tn, fp, fn)
    prec = precisao_manual(tp, fp)
    rec = recall_manual(tp, fn)
    f1 = fbeta_manual(prec, rec, beta=1.0)
    f2 = fbeta_manual(prec, rec, beta=2.0)
    f05 = fbeta_manual(prec, rec, beta=0.5)

    auc = roc_auc_score(y_true, y_proba) if incluir_auc else None

    return ResultadoMetricas(
        threshold=threshold, tp=tp, tn=tn, fp=fp, fn=fn,
        acuracia=acc, precisao=prec, recall=rec,
        f1=f1, f2=f2, f0_5=f05, auc_roc=auc,
    )


def validar_contra_sklearn(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5):
    """
    Roda as métricas manuais E as do scikit-learn lado a lado, para
    provar matematicamente que a implementação manual está correta.
    Retorna um dicionário comparativo.
    """
    y_pred = (y_proba >= threshold).astype(int)

    manual = calcular_metricas(y_true, y_proba, threshold)

    sk = {
        "Acuracia": accuracy_score(y_true, y_pred),
        "Precisao": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": fbeta_score(y_true, y_pred, beta=1.0, zero_division=0),
        "F2": fbeta_score(y_true, y_pred, beta=2.0, zero_division=0),
        "F0.5": fbeta_score(y_true, y_pred, beta=0.5, zero_division=0),
        "AUC-ROC": roc_auc_score(y_true, y_proba),
    }

    manual_dict = manual.resumo_dict()
    comparacao = {
        chave: {
            "manual": manual_dict.get(chave),
            "sklearn": round(valor, 4),
            "diferenca": round(abs((manual_dict.get(chave) or 0) - valor), 8),
        }
        for chave, valor in sk.items()
    }
    return comparacao


def obter_curva_roc(y_true: np.ndarray, y_proba: np.ndarray):
    """Retorna (fpr, tpr, thresholds) para plotar a curva ROC."""
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    return fpr, tpr, thresholds


if __name__ == "__main__":
    # Teste rápido e didático com dados fictícios, incluindo o caso
    # "armadilha da acurácia": modelo que nunca prevê falha.
    rng = np.random.default_rng(0)
    y_true_demo = np.array([0] * 995 + [1] * 5)
    y_proba_demo_burro = np.zeros(1000)  # "modelo preguiçoso": nunca alarma

    print("=== Modelo 'preguiçoso' (nunca prevê falha) ===")
    r = calcular_metricas(y_true_demo, y_proba_demo_burro, threshold=0.5)
    for k, v in r.resumo_dict().items():
        print(f"  {k}: {v}")
    print("  -> Acurácia altíssima, mas Recall = 0: modelo INÚTIL.\n")

    print("=== Validação manual vs. scikit-learn ===")
    y_proba_realista = rng.uniform(0, 1, size=1000)
    comp = validar_contra_sklearn(y_true_demo, y_proba_realista, threshold=0.5)
    for metrica, valores in comp.items():
        print(f"  {metrica:10s} | manual={valores['manual']:.4f} | "
              f"sklearn={valores['sklearn']:.4f} | diff={valores['diferenca']}")
