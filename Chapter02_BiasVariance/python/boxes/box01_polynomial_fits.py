"""
Chapter 2 — Box 2.1
Fit polynomial regressions of degrees 1, 3, 9, 15 predicting
body_mass_g from flipper_length_mm alone. Record train and test MSE
so we can see the bias-variance trade-off directly.
"""

import numpy as np
import pandas as pd

from palmerpenguins import load_penguins
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline


def polynomial_curve(degrees=(1, 3, 9, 15), seed: int = 1) -> pd.DataFrame:
    df = load_penguins().dropna()
    train, test = train_test_split(df, test_size=0.25, random_state=seed)

    rows = []
    for d in degrees:
        m = make_pipeline(PolynomialFeatures(d), LinearRegression())
        m.fit(train[["flipper_length_mm"]], train["body_mass_g"])
        tr = float(np.mean(
            (train["body_mass_g"] - m.predict(train[["flipper_length_mm"]])) ** 2
        ))
        te = float(np.mean(
            (test["body_mass_g"] - m.predict(test[["flipper_length_mm"]])) ** 2
        ))
        rows.append({"degree": d, "train": tr, "test": te})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    res = polynomial_curve()
    print(res.to_string(index=False))
    best_degree = int(res.loc[res["test"].idxmin(), "degree"])
    print(f"\nBest degree by test MSE: {best_degree}")
