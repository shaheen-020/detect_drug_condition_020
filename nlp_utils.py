import string
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer

# Download necessary NLTK data (safe to run multiple times)
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('punkt_tab')

lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def enhance_stopwords():
    """Add custom stopwords if needed."""
    # Example: stop_words.add('drug')
    pass

def preprocess_text(text, use_stemming=False):
    """
    Performs specific NLP steps:
    1. Text cleaning (remove punctuation)
    2. Lowercasing
    3. Tokenization
    4. Stopword Removal
    5. Lemmatization (or Stemming)
    """
    if not isinstance(text, str):
        return ""

    # 1. Text cleaning: Remove punctuation
    # & 2. Lowercasing
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))

    # 3. Tokenization
    tokens = word_tokenize(text)

    # 4. Stopword Removal
    tokens = [word for word in tokens if word not in stop_words]

    # 5. Lemmatization / Stemming
    if use_stemming:
        tokens = [stemmer.stem(word) for word in tokens]
    else:
        tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return " ".join(tokens)
