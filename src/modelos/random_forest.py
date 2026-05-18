from sklearn.ensemble import RandomForestClassifier
import joblib
from TCC.src.k_fold import avaliar_kfold

X = joblib.load('../../data/X.pkl')
y = joblib.load('../../data/y.pkl')

modelo = RandomForestClassifier(random_state=42)
avaliar_kfold(modelo, X, y)
