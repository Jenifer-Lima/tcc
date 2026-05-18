from sklearn.tree import DecisionTreeClassifier
import joblib
from TCC.src.k_fold import avaliar_kfold

X = joblib.load('../../data/X.pkl')
y = joblib.load('../../data/y.pkl')

#max_depth=5 e min_samples=2
modelo = DecisionTreeClassifier(random_state=42, max_depth=5, min_samples_leaf=2)
avaliar_kfold(modelo, X, y)

