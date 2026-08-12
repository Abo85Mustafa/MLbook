# Chapter 2 — Video Lecture Script

**Duration target:** 18–22 minutes
**Slide deck:** `Chapter02_BiasVariance/slides/Chapter2_BiasVariance.pptx`
**Style:** Talk to camera + slide behind. Live code demo in the last third.

---

## Slide 1 — Title (00:00–00:30)

> "Welcome to Chapter 2 of *Machine Learning with R and Python*. In Chapter 1 we fit a model to Palmer Penguins and reported a test-set number. But we never asked whether the model we chose was too simple or too complex for the job. Today we answer that question — and the answer, the bias-variance trade-off, is the single most important idea in this whole book."

**Cue:** advance to Slide 2 when you say "trade-off."

---

## Slide 2 — Two ways a prediction can be wrong (00:30–02:30)

> "A prediction can miss in exactly two structurally different ways. Bias — your model class is too rigid to represent the truth. And variance — your model swings wildly depending on which training sample you happened to see. Bias is a defect of the *class*. Variance is a defect of the *fit*."

Give the two extreme examples:
- Constant model → maximum bias, zero variance.
- Interpolation through every training point → zero training bias, huge variance.

> "Every real model lives somewhere between those two extremes. The whole rest of this book is about where."

---

## Slide 3 — Underfit vs overfit vs well-fit (02:30–04:30)

Walk through the three cases with the small diagram on the slide:

- Underfit: training error high, test error high, small gap. Both bad.
- Overfit: training error tiny, test error much larger, big gap.
- Well-fit: training and test errors both moderate, close together.

> "You can't measure bias and variance directly — you never know the true f. What you *can* measure is the gap between training and test error. That gap is the diagnostic."

---

## Slide 4 — Irreducible error (04:30–05:30)

> "Even the true function f can't predict y exactly if y has noise or depends on unmeasured inputs. This is the irreducible error — sigma-squared. No amount of model tuning removes it. Every learning curve eventually hits this floor and stops."

---

## Slide 5 — The decomposition formula (05:30–08:00)

Show the formula. Read it aloud, term by term:

> "Total expected squared error at a point x, averaged over training sets, equals bias-squared plus variance plus sigma-squared. Bias squared shrinks as your model gets more flexible. Variance grows as your model gets more flexible. There is a complexity somewhere in the middle where the sum is minimized. That is what we're hunting for."

---

## Slide 6 — Complexity knobs across models (08:00–10:00)

Walk through the list — pause on each briefly:

- Polynomial degree (Chapter 4)
- Ridge/Lasso penalty (Chapter 5)
- Tree depth (Chapter 7)
- Number of trees / mtry (Chapter 7)
- Boosting rounds / learning rate (Chapter 8)
- k in kNN
- Neural net depth / dropout / weight decay (Chapter 10)

> "Every method in Parts II and III of this book is fundamentally a different mechanism for choosing where on this trade-off curve you want to sit."

---

## Slide 7 — Empirical case setup (10:00–11:30)

> "Now let's make this visible on real data. Same Palmer Penguins dataset as Chapter 1, same 75/25 split. But this time we predict body mass from just one variable — flipper length — so we can plot everything. And we fit polynomials of degree 1, 3, 9, and 15."

---

## Slide 8 — LIVE CODE DEMO (11:30–17:00)

Screen-share your IDE. Walk through Box 2.1 in whichever language you prefer:

1. Load penguins, drop NAs, split 75/25 with seed 1.
2. Loop over degrees, fit `poly(flipper_length_mm, d)`, compute train MSE and test MSE.
3. Print the results table — talk about what you see:
   > "Look — training MSE monotonically decreases. Every extra degree of freedom lets the polynomial hug the training points a little tighter. That's expected — training error alone can *always* be driven down by adding complexity. But look at test MSE: it drops from degree 1 to degree 3, then flattens, then *climbs sharply* at degree 15."

4. Run Box 2.2 to plot.
5. Point at the U-shape:
   > "This is the bias-variance trade-off, made visible. The left side of the U is the bias region — the model is too simple. The right side is the variance region — the model is chasing noise. And the bottom of the U is where you want to be."

---

## Slide 9 — Diagnostic checklist (17:00–19:00)

Walk through the four diagnostics from §5 of the chapter:

- Read the two curves as one picture.
- Never tune complexity on the test set.
- Bad training error can mean noise, not bias.
- Report the simple model alongside the best complex one.

---

## Slide 10 — What's next (19:00–20:30)

> "So how do we actually pick the best complexity in practice, if we're not allowed to peek at the test set? That's Chapter 3 — cross-validation. And then Chapters 5 through 10 each give you a different, better mechanism for controlling the trade-off. But every one of them is doing the same thing: moving along the U-curve we just drew."

---

## Slide 11 — Exercises (20:30–end)

> "There are five exercises on the site. Exercise 4 is the one I'd like you to actually think about before you code anything else — it's the concept that separates people who talk about overfitting from people who diagnose it. See you in Chapter 3."

---

## Recording tips

- Look at the camera during conceptual slides; look at the screen during the demo.
- Speak the formula slowly — pause between "bias-squared", "plus variance", "plus sigma-squared".
- During the demo, resist the urge to explain every line of code — the interested viewer will pause and read the source. Talk about the *numbers* on screen instead.
- If a take runs long, cut Slide 4 — it's fine to fold irreducible error into Slide 5 with one line.
