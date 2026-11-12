"""CS5760 Homework 4, Part II Q1: basic NLP preprocessing."""
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import wordpunct_tokenize

def preprocess(sentence):
    """Tokenize, remove English stopwords, and stem the remaining words."""
    tokens = wordpunct_tokenize(sentence)
    stop_words = set(stopwords.words("english"))
    filtered = [word for word in tokens if word.isalpha() and word.lower() not in stop_words]
    stemmer = PorterStemmer()
    stemmed = [stemmer.stem(word) for word in filtered]
    print("Original Tokens:", tokens)
    print("Tokens Without Stopwords:", filtered)
    print("Stemmed Words:", stemmed)
    return tokens, filtered, stemmed

if __name__ == "__main__":
    try:
        preprocess("NLP techniques are used in virtual assistants like Alexa and Siri.")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        preprocess("NLP techniques are used in virtual assistants like Alexa and Siri.")
