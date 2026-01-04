from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def train_ml(X_train, y_train, X_test, y_test):
    model = LogisticRegression()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    return model, acc
