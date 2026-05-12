from sklearn.naive_bayes import MultinomialNB
import joblib
from TCC.src.k_fold import dividir_dados, avaliar_kfold, avaliar_holdout

X = joblib.load('../../data/X.pkl')
y = joblib.load('../../data/y.pkl')

X_train, X_test, y_train, y_test = dividir_dados(X, y)

modelo = MultinomialNB()
avaliar_kfold(modelo, X_train, y_train)
avaliar_holdout(modelo, X_train, X_test, y_train, y_test, 'Naive Bayes')

