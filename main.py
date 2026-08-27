"""
Treinamento do classificador de normalização de metadados agrometeorológicos.

Lê a base aumentada (gerada pelo script Agro Metadata Augmentation),
vetoriza o texto, treina um MLPClassifier (scikit-learn) e avalia o
resultado com as métricas definidas no pipeline do projeto: matriz de
confusão, acurácia, precisão, recall e F1-score.
"""

import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42


def carregar_dados(caminho_planilha):
    """Lê a base aumentada e separa texto (X) e classe alvo (y)."""
    df = pd.read_excel(caminho_planilha)
    X = df["texto_sintetico"].astype(str)
    y = df["nome_padronizado"].astype(str)
    return X, y


def criar_pipeline():
    """
    Cria o pipeline combinando a Vetorização e a Rede Neural.

    VETORIZAÇÃO: Feita por n-gramas de CARACTERE (não de palavra).
    Escolha deliberada: os dados têm abreviações curtas (Tmax, IAF, GDA)
    e o próprio pipeline prevê ruído de digitação (typo, acento
    faltando) como parte do problema a resolver. N-gramas de caractere 
    capturam a semelhança entre a forma correta e a forma "suja", ajudando 
    o modelo a generalizar para o tipo de erro que a base de treino simula.
    """
    vetorizador = TfidfVectorizer(
        analyzer="char_wb",  # n-gramas de caractere, respeitando limites de palavra
        ngram_range=(2, 4),
        min_df=1,
        lowercase=True,
    )

    modelo_mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        max_iter=500,
        early_stopping=True,  # reserva parte do treino p/ validação e evita overfitting
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
        verbose=False,
    )

    # O Pipeline encapsula as duas etapas. Quando chamamos pipeline.predict(texto),
    # ele automaticamente passa o texto pelo vetorizador e depois para a rede neural.
    return Pipeline([
        ('vetorizador', vetorizador),
        ('classificador', modelo_mlp)
    ])


def avaliar(pipeline, X_test, y_test_enc, encoder, caminho_matriz_confusao="matriz_confusao.png"):
    # Note que agora passamos o X_test bruto (texto) direto para o pipeline
    y_pred_enc = pipeline.predict(X_test)

    # Volta de número pra nome de classe legível nos relatórios
    y_test = encoder.inverse_transform(y_test_enc)
    y_pred = encoder.inverse_transform(y_pred_enc)

    acuracia = accuracy_score(y_test, y_pred)
    precisao = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    print("\n=== MÉTRICAS GERAIS (média macro entre as classes) ===")
    print(f"Acurácia: {acuracia:.4f}")
    print(f"Precisão: {precisao:.4f}")
    print(f"Recall:   {recall:.4f}")
    print(f"F1-score: {f1:.4f}")

    print("\n=== RELATÓRIO POR CLASSE ===")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Matriz de confusão salva como imagem
    labels_ordenados = sorted(set(y_test))
    matriz = confusion_matrix(y_test, y_pred, labels=labels_ordenados)

    fig, ax = plt.subplots(figsize=(18, 16))
    disp = ConfusionMatrixDisplay(confusion_matrix=matriz, display_labels=labels_ordenados)
    disp.plot(ax=ax, xticks_rotation=90, cmap="Blues", colorbar=False)
    plt.tight_layout()
    plt.savefig(caminho_matriz_confusao, dpi=150)
    plt.close(fig)
    print(f"\nMatriz de confusão salva em: {caminho_matriz_confusao}")

    return {"acuracia": acuracia, "precisao": precisao, "recall": recall, "f1": f1}


def main(caminho_planilha="base_aumentada.xlsx",
         caminho_pipeline="pipeline_modelo.joblib",
         caminho_encoder="label_encoder.joblib",
         caminho_metricas="metricas_treinamento.json"):
    print(f"Lendo base de treino: {caminho_planilha}...")
    X, y = carregar_dados(caminho_planilha)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,  # garante que toda classe apareça em treino E teste
        random_state=RANDOM_STATE,
    )
    print(f"Treino: {len(X_train)} exemplos | Teste: {len(X_test)} exemplos")

    # IMPORTANTE: o MLPClassifier com early_stopping=True tem um bug conhecido
    # do scikit-learn quando as classes são strings (mais de 2 classes).
    # A correção é codificar as classes como números antes de treinar, 
    # e converter de volta nos relatórios.
    encoder = LabelEncoder()
    y_train_enc = encoder.fit_transform(y_train)
    y_test_enc = encoder.transform(y_test)

    print("Construindo e treinando o Pipeline (TF-IDF + MLPClassifier)...")
    pipeline = criar_pipeline()

    # O pipeline treina o vetorizador e a rede neural de uma vez só
    pipeline.fit(X_train, y_train_enc)

    # Extraindo apenas para logar a quantidade de iterações que a rede levou
    mlp_treinado = pipeline.named_steps['classificador']
    print(f"A Rede Neural convergiu em {mlp_treinado.n_iter_} iterações.")

    metricas = avaliar(pipeline, X_test, y_test_enc, encoder)

    # Salvando os artefatos de IA (agora são apenas 2 arquivos em vez de 3)
    joblib.dump(pipeline, caminho_pipeline)
    joblib.dump(encoder, caminho_encoder)

    # Salvando as métricas em formato JSON para documentação
    with open(caminho_metricas, "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=4)

    print(f"\nPipeline unificado salvo em: {caminho_pipeline}")
    print(f"Label encoder salvo em: {caminho_encoder}")
    print(f"Métricas salvas em: {caminho_metricas}")

    return pipeline, encoder, metricas


if __name__ == "__main__":
    main()