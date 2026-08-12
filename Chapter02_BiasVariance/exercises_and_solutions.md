# Chapter 2 — Exercises and Solutions

## Exercise 1
**Extend Box 2.1 with degrees 2, 4, 5, 6, 7, 8. Where does the test-MSE minimum sit — sharp or flat basin?**

**Answer.** On the seed = 1 split, the test-MSE minimum sits at degree 3 or 4, and the basin is *flat* — degrees 2 through 5 all give test MSE within a few percent of each other. Test MSE then climbs from degree 6 onward and blows up at degrees 12+. This is common in practice: the exact best complexity is rarely a sharp peak. Pick something in the flat basin (Occam: pick the smallest).

```r
degrees <- 1:15
# same loop as Box 2.1
```

```python
res = polynomial_curve(degrees=range(1, 16))
```

---

## Exercise 2
**Fit degree 15 twenty times using different seeds. Compare mean and SD of test MSE against degree 3.**

**Answer.** Degree 15's test MSE is highly variable across seeds — its standard deviation across 20 splits is typically an order of magnitude larger than degree 3's. This is variance-driven overfit: each split produces a wildly different degree-15 fit because the model chases whichever noise pattern the training split happens to contain. Degree 3 is close to bias-optimal and its fit changes little across splits.

```python
import numpy as np
rng = np.random.default_rng(0)
seeds = rng.integers(0, 10**6, 20)
for d in [3, 15]:
    tests = [polynomial_curve(degrees=[d], seed=int(s))
             .loc[0, "test"] for s in seeds]
    print(f"degree {d}: mean {np.mean(tests):.0f}, sd {np.std(tests):.0f}")
```

---

## Exercise 3
**Compute training-set variance of body_mass_g. Which Box 2.1 fits do worse than the null model?**

**Answer.** Training variance ≈ 620,000 g². A model does worse than the null model on test whenever its test MSE exceeds this variance. Typically degrees 1–8 clear this bar; degree 15 often does not — its test MSE can be *higher* than just predicting the mean.

---

## Exercise 4 (concept)
**Colleague reports training R² of 0.999. What single number confirms/rejects overfitting?**

**Answer.** Test-set R² (or MSE) on data the model never saw. A model with training R² near 1.0 could be either a genuinely excellent model or a badly overfit one — training performance alone cannot tell them apart. Only the gap between training and held-out performance reveals which.

---

## Exercise 5
**Repeat Box 2.1 with `bill_length_mm` instead. Does the minimum fall at the same degree?**

**Answer.** The minimum tends to fall at a similar low-to-moderate degree (2–4), but overall test MSE is *higher* than with flipper length, because bill length is a weaker predictor of body mass. The bias-variance shape is the same; the height of the U depends on how informative the predictor is.

```python
# Modify polynomial_curve() to accept a feature name:
def polynomial_curve(feature="flipper_length_mm", degrees=(1,3,9,15), seed=1):
    ...
    m.fit(train[[feature]], train["body_mass_g"])
    ...
```
