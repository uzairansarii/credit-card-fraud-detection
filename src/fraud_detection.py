import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from  sklearn.metrics import roc_auc_score

def load_data():
    df = pd.read_csv("../data/creditcard.csv")
    return df


def preprocess(df):
    X = df.drop("Class", axis=1)
    y = df["Class"]

    scaler = StandardScaler()
    X["Amount"] = scaler.fit_transform(X[["Amount"]])

    return train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )


def train_model(X_train, y_train):
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("ROC-AUC:", roc_auc_score(y_test, y_prob))


def main():
    df = load_data()

    print("Dataset shape:", df.shape)
    print("Fraud distribution:")
    print(df["Class"].value_counts())

    X_train, X_test, y_train, y_test = preprocess(df)

    model = train_model(X_train, y_train)
    evaluate(model, X_test, y_test)


if __name__ == "__main__":
    main()



