"""
train.py
========
Treina o modelo de classificação sobre os dados JÁ isolados e
pré-processados (sem leakage), e devolve as probabilidades previstas
para o conjunto de teste.

Escolha do modelo:
    RandomForestClassifier, com `class_weight="balanced"`.
    - Robusto a features em escalas diferentes e a outliers.
    - `class_weight="balanced"` faz o algoritmo penalizar mais os erros
      na classe minoritária (falha) durante o treino, já que ela é
      0,5% dos dados - sem isso, o modelo tenderia a ignorá-la.

Note: NÃO usamos SMOTE/oversampling neste primeiro momento para manter
o pipeline simples e focado no objetivo do trabalho (métricas e
threshold). Isso pode ser citado no relatório como um "próximo passo"
de melhoria (ver README).
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier


def treinar_modelo(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Treina um RandomForestClassifier balanceado para classes."""
    modelo = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    modelo.fit(X_train, y_train)
    return modelo


def prever_probabilidades(modelo: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    """
    Retorna a probabilidade prevista da classe 1 (falha) para cada amostra.
    Essencial para depois aplicarmos thresholds diferentes de 0.5.
    """
    return modelo.predict_proba(X)[:, 1]


if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from data_generator import gerar_dados_sensores
    from preprocessing import isolar_e_preprocessar
    from metrics import calcular_metricas

    df = gerar_dados_sensores()
    dados = isolar_e_preprocessar(df)

    modelo = treinar_modelo(dados.X_train, dados.y_train)
    y_proba = prever_probabilidades(modelo, dados.X_test)

    resultado = calcular_metricas(dados.y_test, y_proba, threshold=0.5)
    print("Métricas no threshold padrão (0.5):")
    for k, v in resultado.resumo_dict().items():
        print(f"  {k}: {v}")

    print("\nImportância das features:")
    for nome, imp in sorted(
        zip(dados.feature_names, modelo.feature_importances_),
        key=lambda x: -x[1],
    ):
        print(f"  {nome}: {imp:.3f}")
