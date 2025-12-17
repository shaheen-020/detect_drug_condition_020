import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
import joblib
from nlp_utils import preprocess_text

def train_model():
    print("Loading data...")
    df = pd.read_csv('Drug.csv')
    
    # Needs 'Condition' and 'Information'
    df = df.dropna(subset=['Condition', 'Information'])
    
    # Filter out rare conditions to improve model quality (optional, but good for demo)
    condition_counts = df['Condition'].value_counts()
    common_conditions = condition_counts[condition_counts > 10].index
    df = df[df['Condition'].isin(common_conditions)]

    print(f"Training on {len(df)} samples for {len(common_conditions)} conditions.")

    print("Preprocessing text... (this may take a moment)")
    df['processed_text'] = df['Information'].apply(preprocess_text)

    X = df['processed_text']
    y = df['Condition']

    # Create a pipeline
    # 1. Vectorization (Bag of Words)
    # 2. TF-IDF Transformation
    # 3. Classifier (Naive Bayes is fast and good for text)
    text_clf = Pipeline([
        ('vect', CountVectorizer()),
        ('tfidf', TfidfTransformer()),
        ('clf', MultinomialNB()),
    ])

    print("Training model...")
    text_clf.fit(X, y)
    
    print("Saving model...")
    joblib.dump(text_clf, 'drug_condition_model.pkl')
    print("Model saved as drug_condition_model.pkl")
    return text_clf

if __name__ == "__main__":
    train_model()
