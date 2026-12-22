import re
import pandas as pd
import streamlit as st
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

@st.cache_resource
def load_and_train():
    for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
        nltk.download(resource, quiet=True)

    data = pd.read_excel("BBD-DATASET.xlsx")
    data = data.drop_duplicates().dropna(subset=["text", "category"]).copy()

    stops = set(stopwords.words("english"))
    lemma = WordNetLemmatizer()

    def clean_text(text):
        text = str(text).lower()
        text = re.sub(r"http\\S+|www\\.\\S+", " ", text)
        text = re.sub(r"[^a-z\\s]", " ", text)
        words = word_tokenize(text)
        words = [lemma.lemmatize(w) for w in words
                 if w not in stops and len(w) > 1]
        return " ".join(words)

    data["clean_text"] = data["text"].apply(clean_text)

    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    features = vectorizer.fit_transform(data["clean_text"])

    classifier = LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=42
    )
    classifier.fit(features, data["category"])
    return vectorizer, classifier

st.set_page_config(page_title="BBC News Classifier", page_icon="📰")
st.title("BBC News Multiclass Text Classifier")
st.write("Enter a news article or paragraph to predict its category.")

try:
    vectorizer, classifier = load_and_train()
    article = st.text_area("Enter news text:", height=180)

    if st.button("Predict category"):
        if article.strip():
            features = vectorizer.transform([article])
            prediction = classifier.predict(features)[0]
            probabilities = classifier.predict_proba(features)[0]

            st.success(f"Predicted category: {prediction.title()}")
            st.subheader("Prediction probabilities")
            st.bar_chart(pd.DataFrame(
                {"Probability": probabilities},
                index=classifier.classes_
            ))
        else:
            st.warning("Please enter some text first.")
except Exception as error:
    st.error(f"Application error: {error}")
    st.info("Check that BBD-DATASET.xlsx is in the same folder as app.py.")
