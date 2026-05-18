from sklearn.neighbors import KNeighborsClassifier
import joblib
from TCC.src.k_fold import avaliar_kfold

X = joblib.load('../../data/X.pkl')
y = joblib.load('../../data/y.pkl')

modelo = KNeighborsClassifier(n_neighbors=5)
avaliar_kfold(modelo, X, y)
