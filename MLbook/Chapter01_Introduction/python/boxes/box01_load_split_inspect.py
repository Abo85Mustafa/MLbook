"""
Chapter 1 — Box 1.1
Load Palmer Penguins, drop rows with any missing values,
and produce a reproducible 75/25 train/test split.
"""

from palmerpenguins import load_penguins
from sklearn.model_selection import train_test_split


def load_split(seed: int = 1):
    df = load_penguins().dropna()
    train, test = train_test_split(df, test_size=0.25, random_state=seed)
    return train, test


if __name__ == "__main__":
    train, test = load_split()
    print(f"Train rows: {len(train)}")
    print(f"Test  rows: {len(test)}")
    print(train.dtypes)
    print(train["body_mass_g"].describe())
    print(train["species"].value_counts())
