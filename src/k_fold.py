import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import classification_report, confusion_matrix, f1_score

import matplotlib.pyplot as plt
import seaborn as sns

#Separar holdout (20% para a avaliação final)
def dividir_dados(X, y, test_size=0.2, random_state=42):
    return train_test_split(
                X, y,
                test_size=test_size,
                stratify=y,
                random_state=random_state)

def avaliar_kfold(modelo, X_train, y_train, n_splits=5, random_state=42):
    k_fold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    metricas = ['f1', 'precision', 'recall', 'accuracy']

    scores = cross_validate(
        modelo, X_train, y_train,
        cv=k_fold,
        scoring=metricas)

    print('\n' + '=' * 60)
    print(f'RESULTADOS DO K-FOLD ({n_splits} folds)')
    print('=' * 60)
    for metrica in metricas:
        valores = scores[f'test_{metrica}']
        print(f'{metrica.capitalize():10s}: {valores.mean():.4f} (+/- {valores.std():.4f})')
    print(f'\nF1 por fold: {scores["test_f1"]}')

    return scores

def avaliar_holdout(modelo, X_train, X_test, y_train, y_test, nome_modelo):
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)

    print('\n' + '=' * 60)
    print('AVALIAÇÃO NO HOLDOUT (dados nunca vistos)')
    print('=' * 60)

    f1_holdout = f1_score(y_test, y_pred)
    print(f'F1 Score: {f1_holdout:.4f}')

    print('\n\nRelatório detalhado:')
    print(classification_report(
            y_test, y_pred,
            target_names=['Não ódio', 'Ódio']
    ))

    plotar_matriz_confusao(y_test, y_pred, nome_modelo)

def plotar_matriz_confusao(y_test, y_pred, nome_modelo="Modelo"):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='YlOrRd',
        xticklabels=['Não Ódio', 'Ódio'],
        yticklabels=['Não Ódio', 'Ódio']
    )

    plt.title(f'Matriz de Confusão - {nome_modelo}', fontsize=14, pad=15)
    plt.xlabel('Previsto', fontsize=12)
    plt.ylabel('Real', fontsize=12)
    plt.tight_layout()
    plt.show()
