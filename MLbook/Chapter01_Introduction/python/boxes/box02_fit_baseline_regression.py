"""
Chapter 1 — Box 1.2
Fit a baseline linear regression on the training split
and score by MSE on the held-out test split.
"""

import numpy as np
import statsmodels.formula.api as smf

from box01_load_split_inspect import load_split


def main():
    train, test = load_split()

    fit = smf.ols(
        "body_mass_g ~ bill_length_mm + bill_depth_mm + flipper_length_mm",
        data=train,
    ).fit()
    print(fit.summary())

    pred = fit.predict(test)
    mse = float(np.mean((test["body_mass_g"] - pred) ** 2))
    rmse = float(np.sqrt(mse))

    print(f"Test MSE : {mse:,.2f}")
    print(f"Test RMSE: {rmse:,.2f} grams")

    # Null-model comparison — predict the training-set mean for every test obs
    null_pred = train["body_mass_g"].mean()
    null_mse = float(np.mean((test["body_mass_g"] - null_pred) ** 2))
    print(f"Null MSE : {null_mse:,.2f}")
    print(f"Improvement over null: {100 * (1 - mse / null_mse):.1f}%")


if __name__ == "__main__":
    main()
