from sklearn.neighbors import KNeighborsClassifier
import joblib
from TCC.src.k_fold import dividir_dados, avaliar_kfold, avaliar_holdout

X = joblib.load('../../data/X.pkl')
y = joblib.load('../../data/y.pkl')

X_train, X_test, y_train, y_test = dividir_dados(X, y)

'''modelo = KNeighborsClassifier(n_neighbors=3)
avaliar_kfold(modelo, X_train, y_train)
avaliar_holdout(modelo, X_train, X_test, y_train, y_test, 'KNN k=3')'''

modelo = KNeighborsClassifier(n_neighbors=5)
avaliar_kfold(modelo, X_train, y_train)
avaliar_holdout(modelo, X_train, X_test, y_train, y_test, 'KNN k=5')

'''modelo = KNeighborsClassifier(n_neighbors=7)
avaliar_kfold(modelo, X_train, y_train)
avaliar_holdout(modelo, X_train, X_test, y_train, y_test, 'KNN k=7')

modelo = KNeighborsClassifier(n_neighbors=11)
avaliar_kfold(modelo, X_train, y_train)
avaliar_holdout(modelo, X_train, X_test, y_train, y_test, 'KNN k=11')

modelo = KNeighborsClassifier(n_neighbors=23)
avaliar_kfold(modelo, X_train, y_train)
avaliar_holdout(modelo, X_train, X_test, y_train, y_test, 'KNN k=23')'''