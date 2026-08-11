"""
Chapter 1 — Box 1.3
Fit a baseline decision tree classifier on the training split
and score by accuracy on the held-out test split.
"""

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix

from box01_load_split_inspect import load_split


def main():
    train, test = load_split()
    features = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm"]

    tree = DecisionTreeClassifier(random_state=1)
    tree.fit(train[features], train["species"])

    acc = tree.score(test[features], test["species"])
    print(f"Test accuracy: {acc:.3f}")

    # Null-model comparison — predict the majority training-set class
    majority = train["species"].value_counts().idxmax()
    null_acc = float((test["species"] == majority).mean())
    print(f"Null accuracy: {null_acc:.3f}")

    # Confusion matrix
    pred = tree.predict(test[features])
    labels = sorted(test["species"].unique())
    cm = confusion_matrix(test["species"], pred, labels=labels)
    print("Confusion matrix (rows=actual, cols=predicted):")
    print(f"labels: {labels}")
    print(cm)


if __name__ == "__main__":
    main()
