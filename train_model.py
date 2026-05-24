import pandas as pd
import re
import nltk
import joblib

from nltk.corpus import stopwords

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score, classification_report

# =========================
# DOWNLOAD NLTK
# =========================
nltk.download('stopwords')

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv('Twitter_Emotion_Dataset.csv')

# =========================
# LOAD KAMUS SINGKATAN
# =========================
kamus_df = pd.read_csv(
    'kamus_singkatan.csv',
    header=None
)

kamus_dict = {}

for row in kamus_df[0]:

    if ';' in row:

        key, value = row.split(';')

        kamus_dict[key.strip()] = value.strip()

# =========================
# STOPWORDS
# =========================
stop_words = set(stopwords.words('indonesian'))

# =========================
# PREPROCESSING
# =========================
def clean_text(text):

    text = text.lower()

    text = re.sub(r"http\S+", "", text)

    text = re.sub(r"@\w+", "", text)

    text = re.sub(r"[^a-zA-Z\s]", "", text)

    words = text.split()

    filtered_words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(filtered_words)

# =========================
# CLEAN DATA
# =========================
df['clean_text'] = df['tweet'].apply(clean_text)

# =========================
# FEATURES & LABEL
# =========================
X = df['clean_text']

y = df['label']

# =========================
# TF-IDF
# =========================
vectorizer = TfidfVectorizer()

X_tfidf = vectorizer.fit_transform(X)

# =========================
# SPLIT DATA
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# MODEL
# =========================
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# =========================
# EVALUATION
# =========================
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print(classification_report(y_test, y_pred))

# =========================
# SAVE MODEL
# =========================
joblib.dump(model, 'emotion_model.pkl')

joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')

print("Model berhasil disimpan!")