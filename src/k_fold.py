from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate

def avaliar_kfold(modelo, X, y, n_splits=10, random_state=42):
    k_fold = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state)

    metricas = ['f1', 'precision', 'recall', 'accuracy']

    scores = cross_validate(
        modelo, X, y,
        cv=k_fold,
        scoring=metricas)

    print('\n' + '=' * 60)
    print(f'RESULTADOS DO K-FOLD ({n_splits} folds)')
    print('=' * 60)

    for metrica in metricas:
        valores = scores[f'test_{metrica}']

        if metrica == 'f1':
            print(f'\n{metrica.upper()} SCORE')
            print(f'Média          : {valores.mean():.4f}')
            print(f'Desvio padrão  : {valores.std():.4f}')
            print(f'Mínimo         : {valores.min():.4f}')
            print(f'Máximo         : {valores.max():.4f}')
            print(f'Valores folds  : {valores}')

        else:

            print(f'\n{metrica.capitalize():10s}: {valores.mean():.4f} (+/- {valores.std():.4f})')

    return scores
