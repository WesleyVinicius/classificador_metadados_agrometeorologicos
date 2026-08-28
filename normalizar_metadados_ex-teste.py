"""
Normalização de metadados agrometeorológicos usando o modelo treinado.

Duas formas de uso:

1. Cabeçalho único (linha de comando ou importado como função):
   python normalizar_metadados_ex-teste.py --texto "Temp Max (C)"

2. Planilha inteira (uma coluna com cabeçalhos crus, sem nome_padronizado):
   python normalizar_metadados_ex-teste.py --planilha entrada.xlsx --coluna nome_original

Em ambos os casos, retorna a classe prevista (nome_padronizado) e a
confiança do modelo (probabilidade), além das alternativas mais próximas
— útil pra sinalizar previsões duvidosas que merecem revisão manual.
"""

import argparse

import joblib
import pandas as pd

CAMINHO_PIPELINE = "pipeline_modelo.joblib"
CAMINHO_ENCODER = "label_encoder.joblib"

LIMIAR_CONFIANCA_BAIXA = 0.5  # abaixo disso, sinaliza pra revisão manual


def carregar_modelo(caminho_pipeline=CAMINHO_PIPELINE, caminho_encoder=CAMINHO_ENCODER):
    pipeline = joblib.load(caminho_pipeline)
    encoder = joblib.load(caminho_encoder)
    return pipeline, encoder


def normalizar_texto(texto, pipeline, encoder, top_k=3):
    """
    Normaliza um único cabeçalho e retorna a previsão + confiança +
    alternativas (top_k classes mais prováveis, com suas probabilidades).
    """
    proba = pipeline.predict_proba([texto])[0]

    # IMPORTANTE: as colunas de predict_proba seguem `pipeline.classes_`,
    # que é o conjunto de rótulos (já codificados como número) que o
    # classificador REALMENTE viu no treino — não necessariamente
    # 0, 1, 2, 3... em sequência. Se alguma classe ficou de fora do
    # treino (ex: no split agrupado, quando todas as variações de um
    # cabeçalho original caem no teste), o índice da coluna e o valor do
    # rótulo codificado passam a divergir. Usar o índice da coluna
    # diretamente como rótulo (sem passar por `pipeline.classes_`) gera
    # previsões erradas silenciosas — foi exatamente esse bug que os
    # testes com cabeçalho novo pegaram.
    rotulos_codificados = pipeline.classes_
    indices_ordenados = proba.argsort()[::-1][:top_k]
    rotulos_ordenados = rotulos_codificados[indices_ordenados]

    classe_prevista = encoder.inverse_transform([rotulos_ordenados[0]])[0]
    confianca = float(proba[indices_ordenados[0]])

    alternativas = [
        {"classe": encoder.inverse_transform([rotulo])[0], "confianca": float(proba[idx])}
        for idx, rotulo in zip(indices_ordenados, rotulos_ordenados)
    ]

    return {
        "texto_original": texto,
        "nome_padronizado_previsto": classe_prevista,
        "confianca": confianca,
        "revisao_manual_recomendada": confianca < LIMIAR_CONFIANCA_BAIXA,
        "alternativas": alternativas,
    }


def normalizar_planilha(caminho_entrada, coluna_entrada, caminho_saida,
                         pipeline, encoder, top_k=3):
    """
    Lê uma planilha com uma coluna de cabeçalhos crus e adiciona as
    colunas de previsão. Não assume que a planilha já tenha
    'nome_padronizado' — é exatamente o caso de uso real (planilha nova,
    ainda não normalizada, chegando pro sistema).
    """
    df = pd.read_excel(caminho_entrada)
    if coluna_entrada not in df.columns:
        raise ValueError(
            f"Coluna '{coluna_entrada}' não encontrada. "
            f"Colunas disponíveis: {list(df.columns)}"
        )

    resultados = [
        normalizar_texto(str(texto), pipeline, encoder, top_k=top_k)
        for texto in df[coluna_entrada]
    ]

    df["nome_padronizado_previsto"] = [r["nome_padronizado_previsto"] for r in resultados]
    df["confianca"] = [round(r["confianca"], 4) for r in resultados]
    df["revisao_manual_recomendada"] = [r["revisao_manual_recomendada"] for r in resultados]
    df["alternativas"] = [
        "; ".join(f"{a['classe']} ({a['confianca']:.2f})" for a in r["alternativas"])
        for r in resultados
    ]

    df.to_excel(caminho_saida, index=False)
    print(f"Planilha normalizada salva em: {caminho_saida}")
    print(f"{df['revisao_manual_recomendada'].sum()} de {len(df)} linhas "
          f"sinalizadas para revisão manual (confiança < {LIMIAR_CONFIANCA_BAIXA}).")
    return df


def main():
    parser = argparse.ArgumentParser(description="Normaliza metadados agrometeorológicos.")
    parser.add_argument("--texto", type=str, help="Um único cabeçalho a normalizar.")
    parser.add_argument("--planilha", type=str, help="Caminho de uma planilha .xlsx com cabeçalhos crus.")
    parser.add_argument("--coluna", type=str, default="nome_original",
                         help="Nome da coluna de cabeçalhos na planilha de entrada.")
    parser.add_argument("--saida", type=str, default="planilha_normalizada.xlsx",
                         help="Caminho de saída da planilha normalizada.")
    args = parser.parse_args()

    pipeline, encoder = carregar_modelo()

    if args.texto:
        resultado = normalizar_texto(args.texto, pipeline, encoder)
        print(f"\nTexto original: {resultado['texto_original']}")
        print(f"Previsão: {resultado['nome_padronizado_previsto']} "
              f"(confiança: {resultado['confianca']:.2%})")
        if resultado["revisao_manual_recomendada"]:
            print("⚠️  Confiança baixa — recomenda-se revisão manual.")
        print("Alternativas:")
        for alt in resultado["alternativas"]:
            print(f"  - {alt['classe']}: {alt['confianca']:.2%}")

    elif args.planilha:
        normalizar_planilha(args.planilha, args.coluna, args.saida, pipeline, encoder)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()