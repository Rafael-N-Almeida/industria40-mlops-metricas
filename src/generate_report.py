"""
generate_report.py
===================
Gera o RELATÓRIO EXECUTIVO EM PDF exigido pelo trabalho, consolidando os
resultados já produzidos pelo pipeline (main.py):

    1) Arquitetura da Solução (isolamento anti Data Leakage)
    2) Quadro Comparativo de Métricas (Acurácia, Matriz de Confusão,
       Precisão, Recall, F1, F2, F0.5, AUC-ROC)
    3) Análise Financeira do Threshold (gráfico Custo vs. Threshold +
       ponto de menor custo + economia em R$ vs. threshold padrão 0.5)
    4) Recomendações MLOps (plano de monitoramento em produção)

Pré-requisito: rodar `python main.py` antes, para que os arquivos em
`outputs/` (CSVs e PNGs) já existam.

Rodar com:  python generate_report.py
"""

import os
from datetime import datetime

import numpy as np
import pandas as pd

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
    PageBreak, HRFlowable, ListFlowable, ListItem, KeepTogether,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")

# ---------------------------------------------------------------------
# Identificação do trabalho (ajuste os dados abaixo se necessário)
# ---------------------------------------------------------------------
AUTOR = "Rafael Nunes Almeida"
DISCIPLINA = "Engenharia de Dados e MLOPs"
PROFESSOR = "Prof. MSc. Hugo Menezes Barra"
INSTITUICAO = "UniSENAI"
LINK_REPOSITORIO = "https://github.com/SEU-USUARIO/SEU-REPOSITORIO"  # <-- ajuste antes de entregar

PALETA_AZUL = colors.HexColor("#1f4e79")
PALETA_AZUL_CLARO = colors.HexColor("#dbe9f5")
PALETA_VERDE = colors.HexColor("#1e7a34")
PALETA_VERMELHO = colors.HexColor("#a83232")
PALETA_CINZA = colors.HexColor("#4d4d4d")


# =======================================================================
# ESTILOS
# =======================================================================
def construir_estilos():
    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="TituloCapa", fontSize=24, leading=30, alignment=TA_CENTER,
        textColor=PALETA_AZUL, spaceAfter=10, fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="SubtituloCapa", fontSize=14, leading=18, alignment=TA_CENTER,
        textColor=PALETA_CINZA, spaceAfter=6, fontName="Helvetica",
    ))
    styles.add(ParagraphStyle(
        name="SecaoTitulo", fontSize=15, leading=19, spaceBefore=14,
        spaceAfter=8, textColor=PALETA_AZUL, fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="SubSecaoTitulo", fontSize=12, leading=15, spaceBefore=10,
        spaceAfter=6, textColor=PALETA_AZUL, fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="CorpoJustificado", fontSize=10.3, leading=15, alignment=TA_JUSTIFY,
        spaceAfter=8, fontName="Helvetica",
    ))
    styles.add(ParagraphStyle(
        name="Destaque", fontSize=10.3, leading=15, alignment=TA_JUSTIFY,
        spaceAfter=8, fontName="Helvetica-Bold", textColor=PALETA_AZUL,
    ))
    styles.add(ParagraphStyle(
        name="Legenda", fontSize=8.7, leading=11, alignment=TA_CENTER,
        textColor=PALETA_CINZA, fontName="Helvetica-Oblique", spaceAfter=12,
    ))
    styles.add(ParagraphStyle(
        name="RodapeCapa", fontSize=9.5, leading=13, alignment=TA_CENTER,
        textColor=PALETA_CINZA,
    ))
    return styles


# =======================================================================
# CABEÇALHO / RODAPÉ DE PÁGINA
# =======================================================================
def cabecalho_rodape(canvas, doc):
    canvas.saveState()
    largura, altura = A4

    # Cabeçalho (a partir da 2a página)
    if doc.page > 1:
        canvas.setStrokeColor(PALETA_AZUL)
        canvas.setLineWidth(0.8)
        canvas.line(2 * cm, altura - 1.5 * cm, largura - 2 * cm, altura - 1.5 * cm)
        canvas.setFont("Helvetica", 8.5)
        canvas.setFillColor(PALETA_CINZA)
        canvas.drawString(2 * cm, altura - 1.35 * cm,
                           "Relatório Executivo — Avaliação de Métricas em Modelos de Classificação")
        canvas.drawRightString(largura - 2 * cm, altura - 1.35 * cm, DISCIPLINA)

    # Rodapé (todas as páginas)
    canvas.setStrokeColor(colors.HexColor("#cccccc"))
    canvas.setLineWidth(0.5)
    canvas.line(2 * cm, 1.5 * cm, largura - 2 * cm, 1.5 * cm)
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(PALETA_CINZA)
    canvas.drawString(2 * cm, 1.1 * cm, f"{AUTOR} — {INSTITUICAO}")
    canvas.drawRightString(largura - 2 * cm, 1.1 * cm, f"Página {doc.page}")
    canvas.restoreState()


# =======================================================================
# CARREGAMENTO DOS DADOS PRODUZIDOS PELO PIPELINE (main.py)
# =======================================================================
def carregar_resultados():
    caminho_metricas = os.path.join(OUTPUT_DIR, "tabela_metricas_por_threshold.csv")
    caminho_resumo = os.path.join(OUTPUT_DIR, "resumo_final.csv")

    if not os.path.exists(caminho_metricas) or not os.path.exists(caminho_resumo):
        raise FileNotFoundError(
            "Arquivos de resultados não encontrados em 'outputs/'. "
            "Rode primeiro 'python main.py' para gerar o pipeline completo."
        )

    df_metricas = pd.read_csv(caminho_metricas)
    df_resumo = pd.read_csv(caminho_resumo).iloc[0]
    return df_metricas, df_resumo


# =======================================================================
# CONSTRUÇÃO DAS SEÇÕES DO RELATÓRIO
# =======================================================================
def secao_capa(styles):
    elementos = [
        Spacer(1, 3.5 * cm),
        Paragraph(INSTITUICAO, styles["SubtituloCapa"]),
        Spacer(1, 1.2 * cm),
        Paragraph("Relatório Executivo", styles["TituloCapa"]),
        Paragraph("Avaliação de Métricas em Modelos de Classificação Desbalanceada",
                   styles["SubtituloCapa"]),
        Spacer(1, 0.4 * cm),
        Paragraph("Detecção de Falhas em Sensores Industriais — Indústria 4.0",
                   styles["SubtituloCapa"]),
        Spacer(1, 4.5 * cm),
        Paragraph(f"<b>Aluno:</b> {AUTOR}", styles["RodapeCapa"]),
        Paragraph(f"<b>Disciplina:</b> {DISCIPLINA}", styles["RodapeCapa"]),
        Paragraph(f"<b>Professor:</b> {PROFESSOR}", styles["RodapeCapa"]),
        Paragraph(f"<b>Data:</b> {datetime.now().strftime('%d/%m/%Y')}", styles["RodapeCapa"]),
        PageBreak(),
    ]
    return elementos


def secao_contexto(styles):
    texto = (
        "Na Indústria 4.0, a digitalização de plantas fabris gera volumes maciços de "
        "dados de sensores em tempo real. Modelos de Machine Learning são empregados "
        "para tomar decisões autônomas e críticas, como detectar falhas em braços "
        "robóticos ou identificar defeitos estruturais antes do processo de "
        "embalagem. Um dos maiores desafios enfrentados pelo Engenheiro de Dados e "
        "MLOps é o forte desbalanceamento de classes: falhas graves representam, "
        "neste estudo, apenas 0,5% do total de leituras operacionais (dataset "
        "sintético de 50.000 registros)."
    )
    texto2 = (
        "Este relatório documenta a arquitetura da solução construída, compara "
        "matematicamente as principais métricas de classificação e apresenta uma "
        "rotina de ajuste dinâmico do threshold de decisão, orientada por custo "
        "financeiro real de operação de planta."
    )
    return [
        Paragraph("1. Contexto do Problema", styles["SecaoTitulo"]),
        Paragraph(texto, styles["CorpoJustificado"]),
        Paragraph(texto2, styles["CorpoJustificado"]),
    ]


def secao_arquitetura(styles):
    elementos = [Paragraph("2. Arquitetura da Solução", styles["SecaoTitulo"])]

    intro = (
        "O pipeline foi implementado de forma modular em Python (VSCode), separado "
        "em componentes independentes e testáveis: geração de dados, "
        "pré-processamento, treinamento, métricas e otimização de threshold. A "
        "figura conceitual do fluxo de dados é:"
    )
    elementos.append(Paragraph(intro, styles["CorpoJustificado"]))

    fluxo = (
        "Dados brutos (sensores) &rarr; <b>Divisão treino/teste (estratificada)</b> "
        "&rarr; Ajuste do scaler <b>apenas no treino</b> &rarr; Transformação do "
        "treino e do teste &rarr; Treinamento do modelo (RandomForest balanceado) "
        "&rarr; Avaliação exclusivamente no conjunto de teste isolado."
    )
    elementos.append(Paragraph(fluxo, styles["Destaque"]))

    elementos.append(Paragraph("2.1 Prevenção de Data Leakage", styles["SubSecaoTitulo"]))
    leakage_texto = (
        "Data Leakage (vazamento de dados) ocorre quando informação estatística do "
        "conjunto de teste influencia, direta ou indiretamente, o treinamento do "
        "modelo. O erro clássico é normalizar/escalonar <i>todo</i> o dataset antes "
        "de separar treino e teste: o <i>scaler</i> aprenderia média e desvio-padrão "
        "que já incluem exemplos que deveriam ser completamente desconhecidos do "
        "modelo. O resultado é uma métrica de teste artificialmente otimista, que "
        "não se sustenta em produção."
    )
    elementos.append(Paragraph(leakage_texto, styles["CorpoJustificado"]))

    prevencao_itens = [
        "O <b>train_test_split</b> foi executado <b>antes</b> de qualquer "
        "transformação, com <b>stratify=y</b> para preservar a proporção de 0,5% "
        "de falhas tanto no treino quanto no teste (essencial dado o "
        "desbalanceamento extremo).",
        "O <b>StandardScaler</b> foi ajustado (<i>fit</i>) exclusivamente com os "
        "dados de treino.",
        "O conjunto de teste foi apenas <i>transformado</i> (<i>transform</i>) com "
        "os parâmetros já aprendidos no treino, nunca participando do <i>fit</i>.",
        "O modelo foi treinado somente com dados de treino já escalonados, e "
        "avaliado somente sobre o conjunto de teste, nunca visto anteriormente.",
    ]
    elementos.append(ListFlowable(
        [ListItem(Paragraph(item, styles["CorpoJustificado"]), leftIndent=8) for item in prevencao_itens],
        bulletType="bullet", start="•",
    ))

    elementos.append(Paragraph("2.2 Modelo utilizado", styles["SubSecaoTitulo"]))
    modelo_texto = (
        "Foi utilizado um <b>RandomForestClassifier</b> (scikit-learn) com "
        "<b>class_weight='balanced'</b>, que ajusta os pesos de treinamento "
        "inversamente proporcionais à frequência de cada classe, penalizando mais "
        "os erros cometidos na classe minoritária (falha) durante o aprendizado."
    )
    elementos.append(Paragraph(modelo_texto, styles["CorpoJustificado"]))

    return elementos


def _tabela_metricas_flowable(df_metricas: pd.DataFrame, styles):
    cabecalho = ["Threshold", "TP", "TN", "FP", "FN", "Acurácia", "Precisão",
                 "Recall", "F1", "F2", "F0.5", "AUC-ROC"]
    dados = [cabecalho]
    for _, linha in df_metricas.iterrows():
        dados.append([
            f"{linha['threshold']:.2f}",
            int(linha["TP"]), int(linha["TN"]), int(linha["FP"]), int(linha["FN"]),
            f"{linha['Acuracia']:.4f}", f"{linha['Precisao']:.4f}",
            f"{linha['Recall']:.4f}", f"{linha['F1']:.4f}", f"{linha['F2']:.4f}",
            f"{linha['F0.5']:.4f}", f"{linha['AUC-ROC']:.4f}",
        ])

    tabela = Table(dados, repeatRows=1, hAlign="CENTER")
    estilo = TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PALETA_AZUL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.6),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bbbbbb")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALETA_AZUL_CLARO]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ])
    # Destaca a linha do threshold padrão (0.50), se existir
    for i, linha in enumerate(df_metricas.itertuples(), start=1):
        if abs(linha.threshold - 0.50) < 1e-6:
            estilo.add("FONTNAME", (0, i), (-1, i), "Helvetica-Bold")
            estilo.add("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fde9c8"))
    tabela.setStyle(estilo)
    return tabela


def secao_metricas(styles, df_metricas: pd.DataFrame):
    elementos = [Paragraph("3. Quadro Comparativo de Métricas", styles["SecaoTitulo"])]

    intro = (
        "A tabela abaixo compara, para diferentes thresholds de decisão, a Matriz "
        "de Confusão completa (TP, TN, FP, FN) e as métricas derivadas dela: "
        "Acurácia, Precisão, Recall, a família F&beta;-Score (F1, F2 e F0.5) e a "
        "AUC-ROC (que independe do threshold). A linha em destaque corresponde ao "
        "threshold padrão (0,50)."
    )
    elementos.append(Paragraph(intro, styles["CorpoJustificado"]))
    elementos.append(Spacer(1, 4))
    elementos.append(_tabela_metricas_flowable(df_metricas, styles))
    elementos.append(Spacer(1, 6))

    linha_05 = df_metricas[np.isclose(df_metricas["threshold"], 0.50)].iloc[0]

    armadilha_texto = (
        f"<b>A armadilha da Acurácia:</b> com 99,5% dos dados sendo da classe "
        f"'Operacional', um modelo ingênuo que <i>nunca</i> prevê falha atingiria "
        f"99,5% de acurácia mesmo sem detectar um único evento crítico (Recall = "
        f"0%). No threshold padrão (0,50), o modelo desenvolvido atinge Acurácia "
        f"de {linha_05['Acuracia']:.2%}, mas o dado que realmente importa "
        f"operacionalmente é o <b>Recall de {linha_05['Recall']:.2%}</b> "
        f"(proporção de falhas reais efetivamente detectadas) e a "
        f"<b>Precisão de {linha_05['Precisao']:.2%}</b> (proporção de alarmes "
        f"que de fato correspondiam a falhas reais)."
    )
    elementos.append(Paragraph(armadilha_texto, styles["CorpoJustificado"]))

    fbeta_texto = (
        "A escolha entre F1, F2 e F0.5 depende de qual erro é mais caro para o "
        "negócio: <b>F2</b> pondera mais o Recall (adequado quando deixar passar "
        "uma falha é muito mais grave que um falso alarme — o cenário desta "
        "planta fabril); <b>F0.5</b> pondera mais a Precisão (adequado quando "
        "cada inspeção/parada tem custo alto e falsos alarmes devem ser "
        "minimizados); <b>F1</b> busca o equilíbrio entre os dois."
    )
    elementos.append(Paragraph(fbeta_texto, styles["CorpoJustificado"]))

    return elementos


def secao_financeira(styles, df_resumo, imagem_custo: str):
    elementos = [Paragraph("4. Análise Financeira do Threshold", styles["SecaoTitulo"])]

    intro = (
        "Cada tipo de decisão do classificador tem um custo operacional distinto: "
        "verdadeiro positivo (manutenção preventiva programada), falso positivo "
        "(inspeção desnecessária) e falso negativo (parada não planejada / risco "
        "de acidente — o cenário mais caro). A rotina de ajuste dinâmico varreu "
        "thresholds de 0,01 a 0,99 e calculou o Custo Total Esperado para cada "
        "um, identificando o ponto de menor custo."
    )
    elementos.append(Paragraph(intro, styles["CorpoJustificado"]))

    if os.path.exists(imagem_custo):
        elementos.append(Spacer(1, 6))
        elementos.append(Image(imagem_custo, width=15.5 * cm, height=9.5 * cm))
        elementos.append(Paragraph(
            "Gráfico 1 — Custo Total Esperado (R$) em função do Threshold de "
            "Decisão. A linha verde marca o threshold de menor custo; a linha "
            "vermelha marca o threshold padrão (0,50).",
            styles["Legenda"],
        ))

    custo_padrao = float(df_resumo["custo_threshold_padrao_reais"])
    custo_otimo = float(df_resumo["custo_threshold_otimo_reais"])
    threshold_otimo = float(df_resumo["threshold_otimo"])
    economia = float(df_resumo["economia_reais"])
    economia_pct = float(df_resumo["economia_percentual"])

    dados_tabela = [
        ["Cenário", "Threshold", "Custo Total Esperado"],
        ["Padrão (referência de mercado)", "0,50", f"R$ {custo_padrao:,.2f}"],
        ["Ótimo (menor custo, ajustado ao negócio)", f"{threshold_otimo:.2f}", f"R$ {custo_otimo:,.2f}"],
    ]
    tabela = Table(dados_tabela, hAlign="CENTER", colWidths=[7.5 * cm, 3 * cm, 5 * cm])
    tabela.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PALETA_AZUL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bbbbbb")),
        ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#d9f0dc")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elementos.append(Spacer(1, 4))
    elementos.append(tabela)
    elementos.append(Spacer(1, 8))

    economia_texto = (
        f"<b>Economia gerada:</b> ao migrar do threshold padrão (0,50) para o "
        f"threshold ótimo ({threshold_otimo:.2f}), o custo total esperado cai de "
        f"R$ {custo_padrao:,.2f} para R$ {custo_otimo:,.2f}, uma "
        f"<b>economia de R$ {economia:,.2f} ({economia_pct:.1f}%)</b> no "
        f"conjunto de teste avaliado. O threshold ótimo é menor que o padrão "
        f"porque o custo de uma falha não detectada é ordens de grandeza maior "
        f"que o custo de um falso alarme — portanto, vale a pena o modelo "
        f"'alarmar mais' para reduzir o risco do pior cenário."
    )
    elementos.append(Paragraph(economia_texto, styles["Destaque"]))

    return elementos


def secao_recomendacoes(styles):
    elementos = [Paragraph("5. Recomendações MLOps para Monitoramento em Produção",
                            styles["SecaoTitulo"])]

    intro = (
        "Um modelo aprovado em teste não garante desempenho estável ao longo do "
        "tempo em produção. Recomenda-se o seguinte plano simples de "
        "monitoramento contínuo:"
    )
    elementos.append(Paragraph(intro, styles["CorpoJustificado"]))

    itens = [
        ("Monitoramento de Data Drift",
         "Acompanhar periodicamente a distribuição das features de entrada "
         "(vibração, temperatura, pressão, corrente, rotação) e compará-la à "
         "distribuição observada no treinamento (ex.: teste estatístico "
         "Kolmogorov-Smirnov ou Population Stability Index). Mudanças no "
         "processo fabril, novos equipamentos ou desgaste de sensores podem "
         "deslocar essa distribuição."),
        ("Monitoramento de Concept Drift (qualidade preditiva)",
         "Acompanhar Recall e Precisão em produção assim que os rótulos reais "
         "de falha estiverem disponíveis (ex.: confirmação da manutenção). "
         "Uma queda de Recall é o alerta mais crítico, pois indica que falhas "
         "reais estão passando despercebidas."),
        ("Reavaliação periódica do Threshold",
         "Os custos operacionais (mão de obra, peças, tempo de parada) mudam "
         "ao longo do tempo. A rotina de otimização de threshold financeiro "
         "(Seção 4) deve ser reexecutada periodicamente (ex.: trimestralmente) "
         "com custos atualizados."),
        ("Re-treinamento programado e versionamento",
         "Definir uma cadência de re-treinamento (ex.: mensal ou por volume de "
         "novos dados rotulados) e versionar dados, modelo e métricas em cada "
         "ciclo, permitindo comparação histórica e rollback caso o novo modelo "
         "performe pior."),
        ("Alertas automatizados",
         "Configurar alertas automáticos para: queda abrupta de Recall, volume "
         "anômalo de alarmes (possível falha de sensor), e latência elevada na "
         "geração de predições."),
        ("Auditoria e registro (logging)",
         "Registrar todas as predições, probabilidades e o threshold vigente "
         "em cada momento, permitindo auditoria futura e análise de causa-raiz "
         "em caso de incidente (falha não detectada)."),
    ]

    itens_flow = []
    for titulo, texto in itens:
        itens_flow.append(ListItem(
            Paragraph(f"<b>{titulo}:</b> {texto}", styles["CorpoJustificado"]),
            leftIndent=8,
        ))
    elementos.append(ListFlowable(itens_flow, bulletType="bullet", start="•"))

    return elementos


def secao_entrega(styles):
    elementos = [Paragraph("6. Entrega e Repositório", styles["SecaoTitulo"])]
    texto = (
        f"O código-fonte modular (.py), o arquivo <b>requirements.txt</b> e o "
        f"<b>README.md</b> explicativo estão disponíveis no repositório Git: "
        f"<font color='#1f4e79'>{LINK_REPOSITORIO}</font>. "
        f"<i>(Substitua este link pelo endereço real do seu repositório antes "
        f"da entrega no AVA.)</i>"
    )
    elementos.append(Paragraph(texto, styles["CorpoJustificado"]))
    return elementos


# =======================================================================
# MONTAGEM FINAL
# =======================================================================
def gerar_relatorio(caminho_saida: str):
    df_metricas, df_resumo = carregar_resultados()
    styles = construir_estilos()

    doc = SimpleDocTemplate(
        caminho_saida, pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=2.2 * cm, bottomMargin=2 * cm,
        title="Relatório Executivo - Avaliação de Métricas em Modelos de Classificação",
        author=AUTOR,
    )

    story = []
    story += secao_capa(styles)
    story += secao_contexto(styles)
    story.append(HRFlowable(width="100%", color=colors.HexColor("#cccccc"), spaceBefore=6, spaceAfter=6))
    story += secao_arquitetura(styles)
    story.append(PageBreak())
    story += secao_metricas(styles, df_metricas)
    story.append(PageBreak())
    story += secao_financeira(styles, df_resumo, os.path.join(OUTPUT_DIR, "grafico_custo_vs_threshold.png"))
    story.append(PageBreak())
    story += secao_recomendacoes(styles)
    story.append(Spacer(1, 10))
    story += secao_entrega(styles)

    doc.build(story, onFirstPage=cabecalho_rodape, onLaterPages=cabecalho_rodape)
    print(f"Relatório gerado com sucesso em: {caminho_saida}")


if __name__ == "__main__":
    caminho_saida = os.path.join(OUTPUT_DIR, "Relatorio_Executivo_Metricas_Classificacao.pdf")
    gerar_relatorio(caminho_saida)
