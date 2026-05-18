from sklearn.svm import SVC, LinearSVC
import joblib
from TCC.src.k_fold import avaliar_kfold

X = joblib.load('../../data/X.pkl')
y = joblib.load('../../data/y.pkl')

'''modelo = SVC(kernel='linear', random_state=42)
avaliar_kfold(modelo, X, y)

modelo2 = SVC(kernel='linear', random_state=42, C=0.1)
avaliar_kfold(modelo2, X, y)'''

modelo3 = SVC(kernel='linear', random_state=42, C=0.5)
avaliar_kfold(modelo3, X, y)
