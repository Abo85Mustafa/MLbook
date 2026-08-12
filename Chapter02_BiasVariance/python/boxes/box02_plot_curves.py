"""
Chapter 2 — Box 2.2
Plot training and test MSE against polynomial degree.
"""

from pathlib import Path
import matplotlib.pyplot as plt

from box01_polynomial_fits import polynomial_curve


def main():
    res = polynomial_curve()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(res["degree"], res["train"], "o-", label="train MSE", linewidth=2)
    ax.plot(res["degree"], res["test"], "s-", label="test MSE", linewidth=2)
    ax.set_xlabel("Polynomial degree")
    ax.set_ylabel(r"MSE ($\mathrm{g}^2$)")
    ax.set_title("Bias-variance trade-off")
    ax.legend()
    fig.tight_layout()

    out = Path(__file__).with_name("bias_variance.png")
    fig.savefig(out, dpi=150)
    print(f"Saved plot: {out}")


if __name__ == "__main__":
    main()
