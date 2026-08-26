"""
preprocessing.py
=================
Responsável pelo ISOLAMENTO dos dados de teste e pelo pré-processamento
correto, prevenindo Data Leakage (vazamento de dados).

>>> O QUE É DATA LEAKAGE E COMO EVITAMOS AQUI <<<

Data Leakage ocorre quando informação do conjunto de TESTE "vaza" para o
treinamento do modelo, direta ou indiretamente. O erro mais comum é:

    ERRADO:
        1. Normalizar/escalar TODO o dataset (fit + transform em tudo)
        2. Só depois dividir em treino/teste

    Por que é errado? Porque o scaler (StandardScaler, por exemplo)
    calcula média e desvio-padrão. Se ele "vê" os dados de teste durante
    o fit(), a média/desvio já carregam informação estatística do teste.
    O modelo, indiretamente, "aprendeu" algo sobre dados que deveria
    nunca ter visto. Isso INFLA artificialmente as métricas de avaliação
    e o modelo terá performance pior em produção do que a medida em teste.

    CORRETO (o que este módulo faz):
        1. Dividir em treino/teste PRIMEIRO (train_test_split)
        2. Ajustar (fit) o scaler e demais transformações SOMENTE
           com os dados de TREINO
        3. Aplicar (transform) essas mesmas transformações no teste,
           sem jamais re-ajustar (fit) nele

Além disso, usamos `stratify=y` no split: como a classe de falha é
extremamente rara (0,5%), sem estratificação corremos o risco de um
split aleatório deixar poucas (ou nenhuma) falha no teste.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "vibracao_mm_s",
    "temperatura_c",
    "pressao_bar",
    "corrente_eletrica_a",
    "rotacao_rpm",
]
TARGET = "falha"


@dataclass
class DadosProcessados:
    """Contêiner organizado com tudo que sai do pipeline de pré-processamento."""
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    feature_names: list


def isolar_e_preprocessar(
    df: pd.DataFrame,
    test_size: float = 0.30,
    random_state: int = 42,
) -> DadosProcessados:
    """
    Executa o isolamento correto treino/teste e o escalonamento das features,
    SEM permitir vazamento de dados (Data Leakage).

    Ordem obrigatória das operações (não trocar!):
        1) Split treino/teste (estratificado pela classe 'falha')
        2) fit() do StandardScaler APENAS no treino
        3) transform() no treino e no teste com o MESMO scaler já ajustado

    Parameters
    ----------
    df : pd.DataFrame
        Dataset bruto (saída de `data_generator.gerar_dados_sensores`).
    test_size : float
        Fração reservada para teste (padrão 30%, valor comum quando a
        classe minoritária é raríssima, para garantir exemplos de falha
        suficientes em teste).
    random_state : int
        Semente para reprodutibilidade do split.

    Returns
    -------
    DadosProcessados
        Estrutura com X_train, X_test, y_train, y_test já escalonados,
        o scaler ajustado (para uso futuro em produção) e os nomes das
        features.
    """
    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    # -----------------------------------------------------------
    # PASSO 1: ISOLAMENTO -> split ANTES de qualquer transformação
    # -----------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,  # mantém a proporção 99,5%/0,5% em ambos os conjuntos
    )

    # -----------------------------------------------------------
    # PASSO 2: fit() SOMENTE no treino
    # -----------------------------------------------------------
    scaler = StandardScaler()
    scaler.fit(X_train)

    # -----------------------------------------------------------
    # PASSO 3: transform() no treino e no teste com o scaler do treino
    # -----------------------------------------------------------
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)  # teste NUNCA participa do fit

    return DadosProcessados(
        X_train=X_train_scaled,
        X_test=X_test_scaled,
        y_train=y_train.to_numpy(),
        y_test=y_test.to_numpy(),
        scaler=scaler,
        feature_names=FEATURES,
    )


if __name__ == "__main__":
    import sys
    sys.path.append("..")
    from data_generator import gerar_dados_sensores

    df = gerar_dados_sensores()
    dados = isolar_e_preprocessar(df)

    print("Formato X_train:", dados.X_train.shape)
    print("Formato X_test :", dados.X_test.shape)
    print("\nProporção de falhas no TREINO: {:.3%}".format(dados.y_train.mean()))
    print("Proporção de falhas no TESTE : {:.3%}".format(dados.y_test.mean()))
    print("\nMédia das features escalonadas no treino (deve ser ~0):")
    print(np.round(dados.X_train.mean(axis=0), 4))
