"""
data_generator.py
==================
Responsável por criar um pipeline REPRODUTÍVEL de dados sintéticos que simulam
sensores de uma planta industrial (Indústria 4.0).

Cenário simulado:
- Sensores de vibração, temperatura, pressão e corrente elétrica de um
  braço robótico / esteira industrial.
- 99,5% das leituras representam operação NORMAL (classe 0).
- 0,5% das leituras representam FALHA (classe 1) - eventos raros e caros.

Reprodutibilidade:
- Um "random_state" fixo garante que, toda vez que o script rodar,
  os mesmos dados sejam gerados (essencial em MLOps: pipelines
  auditáveis e testáveis).
"""

import numpy as np
import pandas as pd


RANDOM_STATE = 42  # semente fixa -> reprodutibilidade


def gerar_dados_sensores(
    n_amostras: int = 50_000,
    taxa_falha: float = 0.005,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Gera um dataset sintético de sensores industriais desbalanceado.

    Features simuladas (todas contínuas, como sensores reais):
        - vibracao_mm_s      : vibração do equipamento (mm/s)
        - temperatura_c      : temperatura do motor/rolamento (°C)
        - pressao_bar        : pressão do sistema hidráulico/pneumático (bar)
        - corrente_eletrica_a: corrente do motor elétrico (A)
        - rotacao_rpm        : rotação do eixo (RPM)

    A lógica de geração injeta um DESLOCAMENTO estatístico nas amostras de
    falha (maior vibração, maior temperatura, corrente anômala, etc.),
    simulando o comportamento físico real de uma máquina antes de quebrar.

    Parameters
    ----------
    n_amostras : int
        Número total de registros (leituras de sensores) a gerar.
    taxa_falha : float
        Proporção da classe minoritária (falha). Padrão: 0.5% (0.005).
    random_state : int
        Semente para reprodutibilidade.

    Returns
    -------
    pd.DataFrame
        Dataset com as features dos sensores + coluna target 'falha'
        (0 = Operacional, 1 = Falha).
    """
    rng = np.random.default_rng(random_state)

    n_falha = int(round(n_amostras * taxa_falha))
    n_operacional = n_amostras - n_falha

    # ---------------------------------------------------------------
    # Classe 0 - OPERACIONAL (comportamento normal da máquina)
    # ---------------------------------------------------------------
    operacional = pd.DataFrame({
        "vibracao_mm_s": rng.normal(loc=2.0, scale=0.5, size=n_operacional),
        "temperatura_c": rng.normal(loc=55.0, scale=4.0, size=n_operacional),
        "pressao_bar": rng.normal(loc=10.0, scale=1.0, size=n_operacional),
        "corrente_eletrica_a": rng.normal(loc=15.0, scale=1.5, size=n_operacional),
        "rotacao_rpm": rng.normal(loc=1750.0, scale=50.0, size=n_operacional),
    })
    operacional["falha"] = 0

    # ---------------------------------------------------------------
    # Classe 1 - FALHA (padrão anômalo: vibração/temperatura mais altas,
    # corrente instável, rotação caindo - sintomas físicos típicos de
    # falha iminente em rolamentos, motores e esteiras)
    # ---------------------------------------------------------------
    # Observação de engenharia: a variância foi propositalmente aumentada
    # e a separação das médias reduzida em relação a uma primeira versão,
    # para simular RUÍDO REAL de sensores e gerar sobreposição parcial
    # entre as classes. Isso é importante para o trabalho: com classes
    # perfeitamente separáveis (AUC = 1.0) não há trade-off nenhum ao
    # mover o threshold, e a análise financeira do threshold perderia o
    # sentido. Com sobreposição realista, diferentes thresholds geram
    # diferentes equilíbrios entre falsos alarmes (FP) e falhas não
    # detectadas (FN) - exatamente o dilema que o Engenheiro de MLOps
    # precisa resolver na prática.
    falha = pd.DataFrame({
        "vibracao_mm_s": rng.normal(loc=3.6, scale=1.9, size=n_falha),
        "temperatura_c": rng.normal(loc=62.0, scale=9.0, size=n_falha),
        "pressao_bar": rng.normal(loc=9.0, scale=2.2, size=n_falha),
        "corrente_eletrica_a": rng.normal(loc=17.3, scale=2.8, size=n_falha),
        "rotacao_rpm": rng.normal(loc=1690.0, scale=150.0, size=n_falha),
    })
    falha["falha"] = 1

    # ---------------------------------------------------------------
    # Junta as duas classes e embaralha (shuffle) para simular a ordem
    # cronológica real de chegada das leituras (não vem tudo agrupado)
    # ---------------------------------------------------------------
    dataset = pd.concat([operacional, falha], ignore_index=True)
    dataset = dataset.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    # Timestamp sintético só para dar "cara" de dado industrial real
    dataset.insert(
        0, "timestamp",
        pd.date_range(end=pd.Timestamp.now(), periods=len(dataset), freq="min")
    )

    return dataset


if __name__ == "__main__":
    df = gerar_dados_sensores()
    print("Shape do dataset:", df.shape)
    print("\nDistribuição de classes:")
    print(df["falha"].value_counts())
    print("\nProporção (%):")
    print((df["falha"].value_counts(normalize=True) * 100).round(3))
    print("\nAmostra dos dados:")
    print(df.head())

    # Salva um CSV de referência (dado "cru", como chegaria de um sensor real)
    df.to_csv("../data/sensores_industriais_raw.csv", index=False)
    print("\nArquivo salvo em: data/sensores_industriais_raw.csv")
