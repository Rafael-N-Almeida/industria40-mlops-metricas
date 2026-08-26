# Trabalho Prático — Engenharia de Dados e MLOps
### Avaliação de Métricas em Modelos de Classificação Desbalanceada

**Disciplina:** Engenharia de Dados e MLOPs — Prof. MSc. Hugo Menezes Barra
**Cenário:** Detecção de falhas em sensores industriais (Indústria 4.0), com
classes fortemente desbalanceadas (99,5% Operacional vs. 0,5% Falha).

---

## 1. Estrutura do projeto

```
industria40_mlops/
├── main.py                     # Orquestra o pipeline completo (rodar este arquivo)
├── requirements.txt            # Dependências do projeto
├── README.md                   # Este arquivo
├── src/
│   ├── data_generator.py       # Geração reprodutível dos dados sintéticos
│   ├── preprocessing.py        # Isolamento treino/teste (anti Data Leakage)
│   ├── train.py                # Treinamento do modelo (RandomForest)
│   ├── metrics.py               # Implementação matemática das métricas
│   ├── threshold_optimizer.py  # Ajuste dinâmico de threshold + análise financeira
│   └── generate_report.py      # Gera o Relatório Executivo em PDF
├── data/
│   └── sensores_industriais_raw.csv   # Dataset bruto gerado
└── outputs/
    ├── tabela_metricas_por_threshold.csv
    ├── custo_por_threshold.csv
    ├── resumo_final.csv
    ├── grafico_curva_roc.png
    ├── grafico_custo_vs_threshold.png
    ├── grafico_precisao_recall_vs_threshold.png
    └── Relatorio_Executivo_Metricas_Classificacao.pdf   # Relatório final (entregável)
```

## 2. Como configurar o ambiente (VSCode)

```bash
# 1. Criar ambiente virtual (dentro da pasta do projeto)
python3 -m venv venv

# 2. Ativar o ambiente
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Instalar as dependências
pip install -r requirements.txt

# 4. Rodar o pipeline completo (gera CSVs e gráficos em outputs/)
python main.py

# 5. Gerar o Relatório Executivo em PDF (usa os arquivos gerados no passo 4)
python src/generate_report.py
```

O relatório final é salvo em `outputs/Relatorio_Executivo_Metricas_Classificacao.pdf`.
Antes de entregar, abra `src/generate_report.py` e ajuste a constante
`LINK_REPOSITORIO` para o endereço real do seu repositório Git (usado na
Seção 6 do relatório).

No VSCode: instale a extensão **Python** (Microsoft) e, ao abrir a pasta do
projeto, selecione o interpretador Python do `venv` criado
(`Ctrl+Shift+P` → "Python: Select Interpreter").

## 3. Bibliotecas utilizadas

| Biblioteca     | Função no projeto                                              |
|----------------|------------------------------------------------------------------|
| `numpy`        | Geração de números aleatórios, operações vetoriais nas métricas |
| `pandas`       | Manipulação de datasets (DataFrames), exportação de CSVs        |
| `scikit-learn` | `train_test_split`, `StandardScaler`, `RandomForestClassifier`, métricas de validação |
| `matplotlib`   | Geração dos gráficos (Curva ROC, Custo vs. Threshold)            |
| `scipy`        | Dependência interna do scikit-learn (operações estatísticas)     |
| `reportlab`    | Geração do Relatório Executivo em PDF                            |

## 4. Arquitetura da solução e prevenção de Data Leakage

O pipeline segue rigorosamente esta ordem (ver `src/preprocessing.py`):

1. **Geração dos dados brutos** (`data_generator.py`).
2. **Split treino/teste ANTES de qualquer transformação**, usando
   `train_test_split(..., stratify=y)` — a estratificação garante que a
   proporção de 0,5% de falhas seja preservada tanto no treino quanto
   no teste, essencial quando a classe minoritária é tão rara.
3. **Ajuste (`fit`) do `StandardScaler` apenas com os dados de treino.**
   O conjunto de teste é transformado (`transform`) com os parâmetros
   (média/desvio) aprendidos exclusivamente no treino, e nunca participa
   do `fit`.
4. **Treinamento do modelo** apenas com os dados de treino já escalonados.
5. **Avaliação** feita exclusivamente sobre o conjunto de teste, que o
   modelo nunca viu em nenhuma etapa anterior.

Isso evita que estatísticas do conjunto de teste "vazem" para o
treinamento, o que inflaria artificialmente as métricas e daria uma falsa
sensação de qualidade do modelo (um problema comum e grave em pipelines
de produção mal desenhados).

## 5. Métricas implementadas

Todas as métricas foram implementadas **manualmente**, a partir da matriz
de confusão (TP, TN, FP, FN), e depois **validadas contra o scikit-learn**
(ver `src/metrics.py` e a saída de `validar_contra_sklearn`), com diferença
numérica desprezível (arredondamento apenas).

- **Acurácia** — mostrado como métrica enganosa no cenário desbalanceado.
- **Matriz de Confusão** (TP, TN, FP, FN).
- **Precisão** — relevante quando o custo de falso alarme é alto.
- **Recall** — relevante quando o custo de não detectar a falha é alto.
- **Família Fβ-Score**: F1 (equilíbrio), F2 (prioriza Recall), F0.5
  (prioriza Precisão).
- **Curva AUC-ROC** — mede a separabilidade das classes independente do
  threshold escolhido.

## 6. Ajuste dinâmico de threshold (análise financeira)

Implementado em `src/threshold_optimizer.py`. Cada tipo de decisão
recebe um custo (valores editáveis na classe `CustosOperacionais`):

| Decisão | Significado                          | Custo (R$) |
|---------|---------------------------------------|-----------:|
| TP      | Falha detectada → manutenção preventiva | 2.500      |
| TN      | Operação normal identificada corretamente | 0        |
| FP      | Falso alarme → inspeção desnecessária | 800        |
| FN      | Falha não detectada → parada não planejada / risco de acidente | 60.000 |

O script varre thresholds de 0.01 a 0.99 e calcula o **Custo Total
Esperado** para cada um, encontrando o ponto de menor custo (threshold
ótimo) e comparando-o ao threshold padrão (0,5). No cenário simulado, o
threshold ótimo migra para um valor **mais baixo** que 0,5 — o que faz
sentido de negócio, já que o custo de uma falha não detectada (FN) é
ordens de grandeza maior que o de um falso alarme (FP), então vale a pena
o modelo "alarmar mais" para não deixar passar falhas reais.

> **Importante:** os valores de custo usados são ilustrativos. No
> relatório final, o aluno pode (e deve) justificar/ajustar esses valores
> com base num cenário real ou hipotético mais detalhado.

## 7. Relatório Executivo em PDF

O script `src/generate_report.py` monta automaticamente o relatório exigido
pelo trabalho, lendo os artefatos produzidos por `main.py` (tabelas CSV e
gráficos PNG em `outputs/`). O PDF contém:

1. Contexto do problema;
2. Arquitetura da solução, com explicação detalhada de como o isolamento
   treino/teste preveniu o Data Leakage;
3. Quadro comparativo de métricas (Acurácia, Matriz de Confusão, Precisão,
   Recall, F1, F2, F0.5, AUC-ROC) para vários thresholds;
4. Análise financeira do threshold (gráfico Custo vs. Threshold, ponto de
   menor custo e economia em R$ frente ao threshold padrão 0,5);
5. Recomendações de MLOps para monitoramento em produção;
6. Seção de entrega, com o link do repositório Git (ajustar antes de
   entregar).

## 8. Próximos passos (a documentar no relatório)

- Testar técnicas de balanceamento de classes (SMOTE, undersampling)
  como comparação ao `class_weight="balanced"` usado aqui.
- Validação cruzada (cross-validation) estratificada, em vez de um único
  split treino/teste.
- Monitoramento em produção (drift de dados, re-treinamento periódico,
  alertas de degradação de Recall) — a ser detalhado na seção de
  Recomendações MLOps do relatório executivo.
