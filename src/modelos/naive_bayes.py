from sklearn.naive_bayes import MultinomialNB
import joblib
from TCC.src.k_fold import avaliar_kfold

X = joblib.load('../../data/X.pkl')
y = joblib.load('../../data/y.pkl')

modelo = MultinomialNB()
avaliar_kfold(modelo, X, y)
