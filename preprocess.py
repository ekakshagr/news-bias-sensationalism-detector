import pandas as pd
from sklearn.preprocessing import LabelEncoder
import nltk
from nltk.corpus import stopwords
import re

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    words = [w for w in text.split() if w not in stop_words]
    return ' '.join(words)

def load_and_preprocess(csv_path="dataset.csv"):
    df = pd.read_csv("dataset.csv", on_bad_lines='skip')
    df['headline'] = df['headline'].apply(clean_text)
    
    # Encode bias_type
    le = LabelEncoder()
    df['bias_type_encoded'] = le.fit_transform(df['bias_type'])
    
    return df, le

if __name__ == "__main__":
    df, le = load_and_preprocess()
    print(df.head())
