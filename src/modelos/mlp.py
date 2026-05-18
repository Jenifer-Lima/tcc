from sklearn.neural_network import MLPClassifier
import joblib
from TCC.src.k_fold import avaliar_kfold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler

X = joblib.load('../../data/X.pkl')
y = joblib.load('../../data/y.pkl')


modelo = Pipeline([
    ('scaler', MaxAbsScaler()),
    ('mlp', MLPClassifier(
        hidden_layer_sizes=(50,),
        alpha=0.1,
        activation='tanh',
        max_iter=1000,
        random_state=42
    ))
])
print('\nAlpha 0.1, max_inter=1000, hidden_layer=50')
avaliar_kfold(modelo, X, y)

'''modelo2 = Pipeline([
    ('scaler', MaxAbsScaler()),
    ('mlp', MLPClassifier(
        alpha=0.1,
        activation='tanh',
        max_iter=1000,
        random_state=42
    ))
])
print('\nAlpha 0.1, max_inter=1000, hidden_layer=100')
avaliar_kfold(modelo2, X, y)'''

