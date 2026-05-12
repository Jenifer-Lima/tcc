from sklearn.neural_network import MLPClassifier
import joblib
from TCC.src.k_fold import dividir_dados, avaliar_kfold, avaliar_holdout
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler

X = joblib.load('../../data/X.pkl')
y = joblib.load('../../data/y.pkl')

X_train, X_test, y_train, y_test = dividir_dados(X, y)

modelo = Pipeline([
    ('scaler', MaxAbsScaler()),
    ('mlp', MLPClassifier(
        hidden_layer_sizes=(100,),
        alpha=0.01,
        max_iter=1000,
        random_state=42
    ))
])

#modelo = MLPClassifier(random_state=42, max_iter=1000)
avaliar_kfold(modelo, X_train, y_train)
avaliar_holdout(modelo, X_train, X_test, y_train, y_test, 'MLP')

"""
Deu 0.79 o f1 score do holdout

configuracoes = {
    'MLP 1 camada (100)': MLPClassifier(
        hidden_layer_sizes=(100,),
        activation='relu',
        max_iter=500,
        random_state=42
    ),
    'MLP 2 camadas (100, 50)': MLPClassifier(
        hidden_layer_sizes=(100, 50),
        activation='relu',
        max_iter=500,
        random_state=42
    ),
    'MLP 1 camada + regularizacao': MLPClassifier(
        hidden_layer_sizes=(100,),
        activation='relu',
        alpha=0.01,
        max_iter=500,
        random_state=42
    ),
    'MLP tanh (100, 50)': MLPClassifier(
        hidden_layer_sizes=(100, 50),
        activation='tanh',
        alpha=0.01,
        max_iter=500,
        random_state=42
    ),
}
for nome, mlp in configuracoes.items():
    modelo = Pipeline([
        ('scaler', MaxAbsScaler()),
        ('mlp', mlp)
    ])
    print(f'{"="*60}')
    print(f'CONFIGURAÇÃO: {nome}')
    print('='*60)
    avaliar_kfold(modelo, X_train, y_train)
    avaliar_holdout(modelo, X_train, X_test, y_train, y_test, nome)
"""