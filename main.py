import pandas as pd
from sklearn.model_selection import train_test_split
from src.preprocess import clean_text
from src.features import extract_features
from src.ml_model import train_ml

df = pd.read_csv("data/raw.csv")
df["cleaned"] = df["text"].apply(clean_text)

X, vectorizer = extract_features(df["cleaned"])
y = df["label"]

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

if len(set(y_train)) < 2:
    raise ValueError("Training data must contain at least two classes")

model, acc = train_ml(X_train, y_train, X_test, y_test)
print("ML Accuracy:", acc)
