from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
import joblib
from TCC.src.k_fold import dividir_dados, avaliar_kfold, avaliar_holdout

X = joblib.load('../../data/X.pkl')
y = joblib.load('../../data/y.pkl')

X_train, X_test, y_train, y_test = dividir_dados(X, y)

modelo = SVC(kernel='linear', random_state=42)
avaliar_kfold(modelo, X_train, y_train)
avaliar_holdout(modelo, X_train, X_test, y_train, y_test, 'SVM - Linear')
'''
modelo = Pipeline([
    ('scaler', MaxAbsScaler()),
    ('svm', SVC(kernel='rbf', random_state=42))
])

avaliar_kfold(modelo, X_train, y_train)
avaliar_holdout(modelo, X_train, X_test, y_train, y_test, 'SVM RBF')'''