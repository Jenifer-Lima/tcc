import pandas as pd
import re
from nltk.corpus import stopwords
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer

stop_words = set(stopwords.words('portuguese'))

def limpar_texto(txt):
    txt = re.sub(r'@NOME', '', txt)  # remover @NOME
    txt = txt.lower()
    txt = re.sub(r'http\S+', '', txt)  # remover links
    txt = re.sub(r'[^a-zà-ú\s]', '', txt)  # remover emojis e pontuação
    txt = re.sub(r'\s+', ' ', txt).strip()
    return txt

def remover_stopwords (txt):
    palavras = txt.split()
    palavras_filtradas = [p for p in palavras if p not in stop_words]
    return ' '.join(palavras_filtradas)

def preprocessar(txt):
    txt = limpar_texto(txt)
    txt = remover_stopwords(txt)
    return txt

#Carregar base balanceada e vetorizar
def carregar_e_vetorizar(file_path, aba='Base_balanceada'):
    df = pd.read_excel(file_path, sheet_name=aba)
    df = df[['comment', 'odio']]
    df['comment'] = df['comment'].apply(preprocessar)

    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(df['comment'])
    y = df['odio']
    print(f'[OK] Textos pré-processados e vetorizados.')
    print(f'     Dimensão da matriz: {X.shape}')
    print(f'     Distribuição das classes:\n{y.value_counts()}')
    return X, y, vectorizer

if __name__ == '__main__':
    base = '../data/MINA-BR_Rotulada_Editada.xlsx'
    X, y, vectorizer = carregar_e_vetorizar(base, aba='Base_balanceada')

    #Salvar dados para usar nos modelos
    joblib.dump(X, '../data/X.pkl')
    joblib.dump(y, '../data/y.pkl')
    joblib.dump(vectorizer, '../data/vectorizer.pkl')
    print('[OK] X, y e vectorizer salvos em ../data/')

y = joblib.load('..data/y.pkl')
print(y.shape)
print(y[:10])
print(pd.Series(y).values_counts())