window.chapterContent = `
<div class="reader-eyebrow">Chapter 02 · Part I · Foundations</div>
<h1>Bias, Variance, and Overfitting</h1>

<nav class="section-nav">
  <a href="#guide"><strong>01</strong> Guide</a>
  <a href="#concepts"><strong>02</strong> Core concepts</a>
  <a href="#methods"><strong>03</strong> Methods &amp; formulas</a>
  <a href="#case"><strong>04</strong> Empirical case</a>
  <a href="#diagnostics"><strong>05</strong> Diagnostics</a>
  <a href="#extensions"><strong>06</strong> Extensions</a>
  <a href="#exercises"><strong>07</strong> Exercises &amp; code</a>
</nav>

<h2 id="guide"><span class="num">01</span>Guide</h2>
<p>Chapter 1 fit a linear regression and a decision tree to the Palmer Penguins data and reported test-set numbers without asking whether either model was too simple or too complex for the job. This chapter answers that question. It introduces the two components of prediction error that every model must trade off — <strong>bias</strong> and <strong>variance</strong> — and shows how the gap between training loss and test loss (introduced but not named in Chapter 1) is the visible symptom of this trade-off.</p>
<p>The concept is universal. Chapter 5's regularization, Chapter 7's random forests, Chapter 8's boosting, Chapter 10's neural network dropout — every method in Parts II–III is, at bottom, a different mechanism for moving along the bias-variance trade-off. Understanding the trade-off in the abstract now saves you from re-deriving it thirteen times.</p>
<p>The empirical case fits polynomial regressions of increasing degree to a single-predictor version of the Palmer Penguins problem, watches training and test error separately as complexity grows, and reads the two curves as diagnostic evidence of underfitting, overfitting, and the sweet spot between them.</p>

<h2 id="concepts"><span class="num">02</span>Core Concepts</h2>
<h3>2.1  Two ways a prediction can be wrong</h3>
<p>A prediction f̂(x) can miss the true value f(x) for two structurally different reasons: the model family you chose can't represent f (<em>bias</em>), or the particular fit you got depends heavily on which training sample you happened to see (<em>variance</em>). Bias is a defect of the model class; variance is a defect of how tightly the fit clings to one specific dataset.</p>
<ul>
  <li><strong>High bias, low variance — underfitting.</strong> The model is too rigid to capture f. It makes similar predictions across training samples, but those predictions are systematically off. A constant model (predict the training mean for every observation) is the extreme case.</li>
  <li><strong>Low bias, high variance — overfitting.</strong> The model is flexible enough to fit f, but also flexible enough to fit the noise in whichever sample it saw. Predictions swing wildly if you re-collect the data. A 15-degree polynomial through 30 data points is the extreme case.</li>
  <li><strong>The middle</strong> — complex enough to represent f but not so complex it chases noise — is what we are looking for. In practice you locate it by watching test error, not training error.</li>
</ul>

<h3>2.2  The visible symptom: train vs. test error</h3>
<p>You cannot observe bias and variance directly, because you never know the true f. What you <em>can</em> observe is the gap between training error and test error, and this gap is the practical fingerprint of the trade-off:</p>
<ul>
  <li><strong>Underfit models:</strong> training error high, test error high, gap small. Both errors are bad because the model is too weak.</li>
  <li><strong>Overfit models:</strong> training error very low, test error high, gap large. The model has learned the training sample specifically, not the pattern that generalizes.</li>
  <li><strong>Well-fit models:</strong> training error moderate, test error close to training error, both near the irreducible noise floor.</li>
</ul>
<p>This chapter's empirical case makes both curves visible.</p>

<h3>2.3  Irreducible error</h3>
<p>Not all prediction error comes from your model. Even the true f can't predict y exactly if y contains measurement noise or depends on inputs you didn't measure. This part of the error — the noise floor σ² — is called <em>irreducible error</em> and no amount of model tuning removes it. Total expected test error decomposes into bias² + variance + σ².</p>

<h2 id="methods"><span class="num">03</span>Methods &amp; Formulas</h2>
<h3>3.1  Expected prediction error at a point</h3>
<p>Fix a test point x. Take a fresh random training set D, fit f̂_D, and predict at x. Repeat many times, average the squared prediction errors. That average — the expected squared error at x over the distribution of training sets — decomposes exactly:</p>
<div class="formula">E[(y − f̂_D(x))²]  =  Bias²[f̂(x)]  +  Var[f̂(x)]  +  σ²</div>
<p>where:</p>
<ul>
  <li><span class="mono">Bias[f̂(x)] = E[f̂_D(x)] − f(x)</span> — how far off the model is on average.</li>
  <li><span class="mono">Var[f̂(x)] = E[(f̂_D(x) − E[f̂_D(x)])²]</span> — how much f̂_D(x) jumps around when D changes.</li>
  <li><span class="mono">σ² = Var[y | x]</span> — irreducible noise in y itself.</li>
</ul>
<p>The formula is exact when loss is squared error; analogous decompositions exist for other losses. The takeaway is invariant across losses: total error is not one thing you can push to zero, it is a sum of a term (bias²) that shrinks as the model gets more flexible and a term (variance) that grows. There is a complexity in between where the sum is minimized.</p>

<h3>3.2  Model complexity as the knob</h3>
<p>Every model family has at least one dial that trades bias for variance:</p>
<ul>
  <li>Polynomial regression — the polynomial degree (Chapter 4)</li>
  <li>Ridge / Lasso — the penalty strength λ (Chapter 5)</li>
  <li>Decision tree — depth, minimum node size (Chapter 7)</li>
  <li>Random forest — number of trees, mtry (Chapter 7)</li>
  <li>Boosting — number of rounds, learning rate, max depth (Chapter 8)</li>
  <li>k-nearest neighbours — k (small k = high variance)</li>
  <li>Neural network — layers, width, dropout, weight decay, epochs (Chapter 10)</li>
</ul>
<p>Chapter 3 introduces cross-validation, the standard tool for picking a value of this dial without cheating on your test set.</p>

<h2 id="case"><span class="num">04</span>Empirical Case: Polynomial Regression on Palmer Penguins</h2>
<p>We predict body mass from a single predictor (flipper length) using polynomial regressions of degree 1, 3, 9, and 15, on the same 75/25 split as Chapter 1. Restricting to one predictor keeps the story visualisable; the same pattern holds in high dimensions.</p>
<p>For each degree we record training MSE and test MSE. The U-shape of test MSE against complexity is the bias-variance trade-off made visible.</p>

<div class="code-box">
  <div class="code-box-title"><span class="box-num">Box 2.1</span> Fit polynomials of varying degree</div>
  <div class="code-columns">
    <div class="code-column">
      <div class="code-header"><span class="lang">R</span> polyfit.R</div>
      <pre class="code-block">library(palmerpenguins); library(dplyr)
df &lt;- penguins %&gt;% na.omit()
set.seed(1)
idx &lt;- sample(nrow(df), 0.75 * nrow(df))
train &lt;- df[idx, ]; test &lt;- df[-idx, ]

degrees &lt;- c(1, 3, 9, 15)
results &lt;- data.frame()
for (d in degrees) {
  fit &lt;- lm(body_mass_g ~ poly(flipper_length_mm, d),
            data = train)
  train_mse &lt;- mean(residuals(fit)^2)
  test_mse  &lt;- mean((test$body_mass_g -
                     predict(fit, test))^2)
  results &lt;- rbind(results,
    data.frame(degree=d, train=train_mse, test=test_mse))
}
print(results)</pre>
      <div class="code-links"><a href="Chapter02_BiasVariance/R/boxes/box01_polynomial_fits.R">R source ↗</a></div>
    </div>
    <div class="code-column">
      <div class="code-header"><span class="lang">Py</span> polyfit.py</div>
      <pre class="code-block">from palmerpenguins import load_penguins
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
import numpy as np, pandas as pd

df = load_penguins().dropna()
train, test = train_test_split(df, test_size=0.25,
                               random_state=1)

rows = []
for d in [1, 3, 9, 15]:
    m = make_pipeline(PolynomialFeatures(d),
                      LinearRegression())
    m.fit(train[['flipper_length_mm']],
          train['body_mass_g'])
    tr = np.mean((train['body_mass_g'] -
        m.predict(train[['flipper_length_mm']]))**2)
    te = np.mean((test['body_mass_g'] -
        m.predict(test[['flipper_length_mm']]))**2)
    rows.append({'degree': d, 'train': tr, 'test': te})
print(pd.DataFrame(rows))</pre>
      <div class="code-links"><a href="Chapter02_BiasVariance/python/boxes/box01_polynomial_fits.py">Python source ↗</a></div>
    </div>
  </div>
</div>

<div class="code-box">
  <div class="code-box-title"><span class="box-num">Box 2.2</span> Plot the two curves</div>
  <div class="code-columns">
    <div class="code-column">
      <div class="code-header"><span class="lang">R</span> plot_curves.R</div>
      <pre class="code-block">library(ggplot2); library(tidyr)
long &lt;- pivot_longer(results, c(train, test),
                     names_to='split', values_to='mse')
ggplot(long, aes(degree, mse, colour = split)) +
  geom_line(size = 1) + geom_point(size = 3) +
  scale_x_continuous(breaks = degrees) +
  labs(x = 'Polynomial degree',
       y = 'MSE (g^2)',
       title = 'Bias-variance trade-off')</pre>
      <div class="code-links"><a href="Chapter02_BiasVariance/R/boxes/box02_plot_curves.R">R source ↗</a></div>
    </div>
    <div class="code-column">
      <div class="code-header"><span class="lang">Py</span> plot_curves.py</div>
      <pre class="code-block">import matplotlib.pyplot as plt
res = pd.DataFrame(rows)
plt.plot(res.degree, res.train, 'o-', label='train')
plt.plot(res.degree, res.test,  's-', label='test')
plt.xlabel('Polynomial degree')
plt.ylabel('MSE (g^2)')
plt.title('Bias-variance trade-off')
plt.legend(); plt.tight_layout(); plt.show()</pre>
      <div class="code-links"><a href="Chapter02_BiasVariance/python/boxes/box02_plot_curves.py">Python source ↗</a></div>
    </div>
  </div>
</div>

<p><strong>Expected pattern:</strong> training MSE decreases monotonically with degree (higher-degree polynomials can always match the training points more tightly). Test MSE is high at degree 1 (underfit), falls to a minimum somewhere around degree 3, then rises at degree 9 and rises sharply at degree 15 (overfit — the model is chasing noise). The best model is the one that minimises test MSE, not training MSE.</p>

<h2 id="diagnostics"><span class="num">05</span>Diagnostics</h2>
<ul>
  <li><strong>Read the two curves as one picture.</strong> A large gap between low training MSE and higher test MSE is the fingerprint of variance-driven overfit. A small gap where both are high is the fingerprint of bias-driven underfit.</li>
  <li><strong>Don't tune complexity on the test set.</strong> In this chapter we watched test MSE change with degree — that is a demonstration, not a workflow. In practice you tune complexity on a validation set or via k-fold cross-validation (Chapter 3), and only touch the test set to report the final number.</li>
  <li><strong>Bad-looking training error doesn't always mean bias</strong> — it can mean the target has genuine noise. If train and test MSE flatten out at the same level as complexity grows, you have hit σ² and no more complexity will help.</li>
  <li><strong>Very-low-complexity models are often robust</strong> and worth reporting alongside the best complex one. If a linear regression comes within a few percent of a boosted ensemble, the ensemble may not be worth the interpretability cost.</li>
</ul>

<h2 id="extensions"><span class="num">06</span>Extensions</h2>
<p>The bias-variance trade-off is one thing. The rest of the book is a catalogue of mechanisms for controlling it:</p>
<ul>
  <li><strong>Chapter 3</strong> — k-fold cross-validation gives a more stable estimate of test MSE, so you can pick the best complexity without a lucky/unlucky single split.</li>
  <li><strong>Chapter 5</strong> — Ridge and Lasso shrink coefficients toward zero, buying reduced variance at the cost of some bias.</li>
  <li><strong>Chapter 7</strong> — Random forests average many high-variance trees; averaging cuts variance without adding much bias.</li>
  <li><strong>Chapter 8</strong> — Boosting builds a strong learner by sequentially reducing bias from a stack of weak learners, with regularization to keep variance in check.</li>
  <li><strong>Chapter 10</strong> — Neural network dropout, early stopping, and weight decay are variance-reducing regularizers on very-high-capacity models.</li>
</ul>

<h2 id="exercises"><span class="num">07</span>Exercises &amp; Code</h2>
<div class="exercises">
  <ol>
    <li>Extend Box 2.1 with degrees 2, 4, 5, 6, 7, 8 as well. Where exactly does the test-MSE minimum sit? Is it a sharp minimum or a flat basin?</li>
    <li>Fit degree 15 twenty times using twenty different random seeds for the train/test split. Report the mean and standard deviation of test MSE. Do the same for degree 3. Which model's test MSE is more variable across splits? Why?</li>
    <li>Compute the training-set variance of body_mass_g. Compare it to the training and test MSEs from Box 2.1's fits. Which fits do worse than the null model (which has training MSE equal to the training variance)?</li>
    <li>(Concept, no code) A colleague reports that their model achieves a training R² of 0.999. You suspect overfitting. What single number should you ask for to confirm or reject that suspicion, and why?</li>
    <li>Repeat Box 2.1 using <span class="mono">bill_length_mm</span> as the single predictor instead of <span class="mono">flipper_length_mm</span>. Does the test-MSE minimum still fall at the same degree?</li>
  </ol>
  <p style="margin-top:1rem;"><a href="Chapter02_BiasVariance/exercises_and_solutions.md">→ Solutions</a></p>
</div>

<div class="callout" style="margin-top:2rem;">
  <strong>Download:</strong>
  <a href="docs/ML_with_R_and_Python_Chapter2_BiasVariance.docx">Chapter 2 as Word (.docx)</a>
  · <a href="Chapter02_BiasVariance/slides/Chapter2_BiasVariance.pptx">Slide deck (.pptx)</a>
  · <a href="Chapter02_BiasVariance/">Chapter 2 code folder</a>
  · <a href="Chapter02_BiasVariance/video_script.md">Video lecture script</a>
</div>
`;
