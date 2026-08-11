# Chapter 1 — Exercises and Solutions

Each exercise is solved briefly with reasoning, then a code sketch in R and Python.
Full runnable scripts are in `R/exercises/` and `python/exercises/` (to be added).

---

## Exercise 1
**Refit Box 1.2 using only `flipper_length_mm` as a predictor. Does test MSE improve or worsen?**

**Answer.** Test MSE gets *worse* (larger). Bill length and bill depth both carry information about body mass that flipper length alone cannot capture, so dropping them removes signal without removing enough estimation variance to compensate. A model with fewer predictors than the data supports is *underfit*.

```r
# R
fit1 <- lm(body_mass_g ~ flipper_length_mm, data = train)
mse1 <- mean((test$body_mass_g - predict(fit1, test))^2)
```

```python
# Python
fit1 = smf.ols("body_mass_g ~ flipper_length_mm", data=train).fit()
mse1 = np.mean((test["body_mass_g"] - fit1.predict(test)) ** 2)
```

---

## Exercise 2
**Compute the null-model MSE and compare it to Box 1.2's fitted MSE.**

**Answer.** The null model predicts `mean(train$body_mass_g)` for every test observation. Its MSE is roughly the variance of the training target. The fitted three-predictor model improves on this by a large percentage (typically 70–80% reduction) because bill and flipper measurements are strongly correlated with mass.

```r
null_mse <- mean((test$body_mass_g - mean(train$body_mass_g))^2)
improvement <- 100 * (1 - mse / null_mse)
```

```python
null_mse = np.mean((test["body_mass_g"] - train["body_mass_g"].mean()) ** 2)
improvement = 100 * (1 - mse / null_mse)
```

---

## Exercise 3
**Compute the null-model accuracy for species and compare it to Box 1.3.**

**Answer.** The null classifier always predicts the majority training-set species (Adélie, roughly 44% of the data). The tree achieves accuracy well above this — usually 90%+ — because the three measurements separate the three species almost linearly.

```r
majority <- names(sort(table(train$species), decreasing = TRUE))[1]
null_acc <- mean(test$species == majority)
```

```python
majority = train["species"].value_counts().idxmax()
null_acc = float((test["species"] == majority).mean())
```

---

## Exercise 4
**Change the random seed to three different values, report the range of MSE and accuracy.**

**Answer.** You will see MSE vary by tens of thousands of grams² and accuracy by 1–3 percentage points across seeds. This is the point: a single train/test split gives one *estimate* of test performance, not a fixed truth. Report a single-split number only when accompanied by its uncertainty. Chapter 3 replaces the single split with k-fold cross-validation to get a much more stable estimate.

---

## Exercise 5 (Extension, previews Chapter 4)
**Add bill depth × species interaction to Box 1.2's regression. Does test MSE improve?**

**Answer.** Usually yes, slightly, because bill depth relates to body mass differently in each species (Adélie and Chinstrap have deeper, shorter bills; Gentoo have longer, shallower ones). An interaction term lets the slope of bill depth differ by species, which the additive model cannot.

```r
fit_int <- lm(body_mass_g ~ bill_length_mm + bill_depth_mm * species +
                flipper_length_mm, data = train)
mse_int <- mean((test$body_mass_g - predict(fit_int, test))^2)
```

```python
fit_int = smf.ols(
  "body_mass_g ~ bill_length_mm + bill_depth_mm * species + flipper_length_mm",
  data=train,
).fit()
mse_int = np.mean((test["body_mass_g"] - fit_int.predict(test)) ** 2)
```
