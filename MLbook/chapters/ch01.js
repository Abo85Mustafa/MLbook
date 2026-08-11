window.chapterContent = `
<div class="reader-eyebrow">Chapter 01 · Part I · Foundations</div>
<h1>Introduction: The ML Question, Data, and Workflow</h1>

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
<p>Every model in this book answers the same underlying question: given data we already have, what can we say about data we don't have yet? Machine learning is the discipline of turning that question into a procedure — one that fits a pattern, checks honestly whether the pattern generalizes, and explains what it found. This book organizes every chapter around that same three-step principle: <strong>fit, generalize, explain</strong>.</p>
<p>This chapter sets up the vocabulary, data structures, and workflow that every later chapter reuses. It does not introduce a specific algorithm in depth — instead it builds the scaffolding (training data, validation, evaluation, the fit-generalize-explain cycle) that Chapters 2 onward will fill in with regression, trees, boosting, neural networks, and unsupervised methods.</p>
<p>As with every chapter, the empirical case and exercises are worked twice: once in R, once in Python. The two languages are treated as equally first-class throughout — neither is the "main" implementation and neither is an afterthought.</p>

<h2 id="concepts"><span class="num">02</span>Core Concepts</h2>
<h3>2.1  What machine learning is</h3>
<p>Machine learning fits a function to data rather than specifying that function by hand. Given features X and a target y, we search for a function f-hat such that f-hat(X) is close to y — "close" defined by a loss function we choose deliberately, because that choice shapes everything downstream.</p>
<ul>
  <li><strong>Supervised learning:</strong> y is observed during training (regression when y is continuous, classification when y is categorical). Chapters 4–10 live here.</li>
  <li><strong>Unsupervised learning:</strong> no y is observed; the goal is structure in X itself (clusters, lower-dimensional representations). Chapters 11–12 live here.</li>
  <li><strong>Prediction vs. inference:</strong> prediction asks "what will y be"; inference asks "why" or "by how much does X move y, holding other things fixed." This book leans toward prediction, but Chapter 13 (interpretability) brings inference-style questions back in.</li>
</ul>

<h3>2.2  Data structures</h3>
<p>Most of this book works with tabular data: rows are observations (units), columns are variables. We split columns into <em>features</em> (X) — the inputs available at prediction time — and a <em>target</em> (y) — the quantity we want to predict. A model is a mapping learned from a training sample; it is only useful to the extent it generalizes to observations it has not seen.</p>

<h3>2.3  The workflow</h3>
<p>Every empirical case in this book, regardless of the method, follows the same six moves:</p>
<ol>
  <li>Load and inspect the data — types, missingness, target distribution.</li>
  <li>Split — separate training data from data reserved purely for evaluation.</li>
  <li>Fit — estimate the model on training data only.</li>
  <li>Evaluate — score the fitted model on held-out data using a loss/metric appropriate to the task.</li>
  <li>Diagnose — check whether the fit is trustworthy (over/underfitting, leakage, imbalance).</li>
  <li>Interpret — say what the model learned, in terms a domain reader can use.</li>
</ol>
<p>Steps 1–2 and 4–5 barely change across the whole book; step 3 is where each chapter introduces something new.</p>

<h2 id="methods"><span class="num">03</span>Methods &amp; Formulas</h2>
<h3>3.1  Notation used throughout the book</h3>
<ul>
  <li><span class="mono">X</span> — the n × p feature matrix; <span class="mono">x_i</span> the i-th observation's feature vector.</li>
  <li><span class="mono">y</span> — the target vector; <span class="mono">y_i</span> the i-th observation's target value.</li>
  <li><span class="mono">f̂</span> — the fitted model, an estimate of the true (unknown) relationship f.</li>
  <li><span class="mono">L(y, f̂(x))</span> — a loss function scoring how wrong a single prediction is.</li>
  <li><span class="mono">D_train, D_test</span> — training and test partitions, disjoint.</li>
</ul>

<h3>3.2  The learning objective</h3>
<p>Fitting a model means choosing f̂, from some family of candidate functions, to minimize average loss on the training data:</p>
<div class="formula">f̂ = argmin_f  (1/n) · Σ L(y_i, f(x_i))    for i = 1 … n, evaluated on D_train</div>
<p>The number that matters, though, is not training loss but <em>test loss</em> — average loss computed on D_test, data the fit never saw. The gap between the two is the central diagnostic of this entire book, formalized in Chapter 2.</p>

<h3>3.3  Two baseline metrics</h3>
<ul>
  <li><strong>Regression — Mean Squared Error:</strong> <span class="mono">MSE = (1/n) · Σ (y_i − f̂(x_i))²</span></li>
  <li><strong>Classification — Accuracy:</strong> fraction of observations where the predicted class equals the true class.</li>
</ul>
<p>Both are revisited critically in Chapter 3 — MSE is sensitive to outliers, and accuracy is misleading under class imbalance — but they are the right place to start.</p>

<h2 id="case"><span class="num">04</span>Empirical Case: Palmer Penguins</h2>
<p>The empirical case for this chapter uses the Palmer Penguins dataset — 344 penguins from three species on islands near Palmer Station, Antarctica, with bill length, bill depth, flipper length, and body mass recorded for each bird. It is small enough to inspect by eye and available as a first-class package in both R and Python.</p>
<p>We work the six-step workflow from §2.3 twice: a regression task (predict body mass from bill and flipper measurements) and a classification task (predict species from the same measurements). Neither model is tuned — the point of Chapter 1 is the scaffolding, not model quality — so both use a plain linear regression and a plain decision tree as placeholders that later chapters will replace with better-motivated methods.</p>

<div class="code-box">
  <div class="code-box-title"><span class="box-num">Box 1.1</span> Load, split, and inspect</div>
  <div class="code-columns">
    <div class="code-column">
      <div class="code-header"><span class="lang">R</span> load-split.R</div>
      <pre class="code-block">library(palmerpenguins)
library(dplyr)

df &lt;- penguins %&gt;% na.omit()

set.seed(1)
n &lt;- nrow(df)
train_idx &lt;- sample(n, size = 0.75 * n)
train &lt;- df[train_idx, ]
test  &lt;- df[-train_idx, ]

nrow(train); nrow(test)</pre>
      <div class="code-links"><a href="Chapter01_Introduction/R/boxes/box01_load_split_inspect.R">R source ↗</a></div>
    </div>
    <div class="code-column">
      <div class="code-header"><span class="lang">Py</span> load_split.py</div>
      <pre class="code-block">from palmerpenguins import load_penguins
from sklearn.model_selection import train_test_split

df = load_penguins().dropna()

train, test = train_test_split(
    df, test_size=0.25, random_state=1
)

len(train), len(test)</pre>
      <div class="code-links"><a href="Chapter01_Introduction/python/boxes/box01_load_split_inspect.py">Python source ↗</a></div>
    </div>
  </div>
</div>

<div class="code-box">
  <div class="code-box-title"><span class="box-num">Box 1.2</span> Fit and evaluate a baseline regression</div>
  <div class="code-columns">
    <div class="code-column">
      <div class="code-header"><span class="lang">R</span> baseline-lm.R</div>
      <pre class="code-block">fit &lt;- lm(
  body_mass_g ~ bill_length_mm +
    bill_depth_mm + flipper_length_mm,
  data = train)

pred &lt;- predict(fit, newdata = test)
mse  &lt;- mean((test$body_mass_g - pred)^2)
mse</pre>
      <div class="code-links"><a href="Chapter01_Introduction/R/boxes/box02_fit_baseline_regression.R">R source ↗</a></div>
    </div>
    <div class="code-column">
      <div class="code-header"><span class="lang">Py</span> baseline_lm.py</div>
      <pre class="code-block">import statsmodels.formula.api as smf
import numpy as np

fit = smf.ols(
  'body_mass_g ~ bill_length_mm + '
  'bill_depth_mm + flipper_length_mm',
  data=train).fit()

pred = fit.predict(test)
mse = np.mean((test['body_mass_g'] - pred)**2)
mse</pre>
      <div class="code-links"><a href="Chapter01_Introduction/python/boxes/box02_fit_baseline_regression.py">Python source ↗</a></div>
    </div>
  </div>
</div>

<div class="code-box">
  <div class="code-box-title"><span class="box-num">Box 1.3</span> Fit and evaluate a baseline classifier</div>
  <div class="code-columns">
    <div class="code-column">
      <div class="code-header"><span class="lang">R</span> baseline-tree.R</div>
      <pre class="code-block">library(rpart)

tree &lt;- rpart(species ~ bill_length_mm +
  bill_depth_mm + flipper_length_mm,
  data = train, method = 'class')

pred &lt;- predict(tree, test, type = 'class')
acc  &lt;- mean(pred == test$species)
acc</pre>
      <div class="code-links"><a href="Chapter01_Introduction/R/boxes/box03_fit_baseline_classifier.R">R source ↗</a></div>
    </div>
    <div class="code-column">
      <div class="code-header"><span class="lang">Py</span> baseline_tree.py</div>
      <pre class="code-block">from sklearn.tree import DecisionTreeClassifier

features = ['bill_length_mm', 'bill_depth_mm',
            'flipper_length_mm']
tree = DecisionTreeClassifier(random_state=1)
tree.fit(train[features], train['species'])

acc = tree.score(test[features], test['species'])
acc</pre>
      <div class="code-links"><a href="Chapter01_Introduction/python/boxes/box03_fit_baseline_classifier.py">Python source ↗</a></div>
    </div>
  </div>
</div>

<h2 id="diagnostics"><span class="num">05</span>Diagnostics</h2>
<p>Before trusting any number produced above, run these checks — they apply to every chapter that follows, not just this one:</p>
<ul>
  <li><strong>Leakage:</strong> confirm no information from the test split touched training — no summary statistic (mean, scaler, encoder) fit on the full data before the split.</li>
  <li><strong>Target distribution:</strong> check for skew in body_mass_g and class imbalance across species; both affect whether MSE/accuracy are the right metrics.</li>
  <li><strong>Missingness:</strong> penguins with any missing measurement were dropped — reasonable here since it is a small fraction of rows, but this is a modeling decision, not a formality.</li>
  <li><strong>Reproducibility:</strong> a fixed random seed makes the split reproducible. Record the seed alongside any reported metric.</li>
  <li><strong>Null-model sanity check:</strong> compare the fitted MSE/accuracy against a trivial baseline (predict the training mean; predict the majority class).</li>
</ul>

<h2 id="extensions"><span class="num">06</span>Extensions</h2>
<p>This chapter deliberately used the simplest available model for each task so the workflow, not the algorithm, stayed in focus. Every later chapter revisits this same Palmer-Penguins-style scaffolding with a more capable method:</p>
<ul>
  <li><strong>Chapter 2</strong> formalizes why the linear regression above will underfit some relationships and overfit others.</li>
  <li><strong>Chapter 3</strong> replaces the single 75/25 split with k-fold cross-validation.</li>
  <li><strong>Chapters 5–6</strong> extend the linear model with regularization and with logistic regression.</li>
  <li><strong>Chapters 7–9</strong> replace the single tree with random forests, boosting, and SVMs.</li>
  <li><strong>Chapter 10</strong> extends the cycle to feedforward neural networks.</li>
  <li><strong>Chapters 11–12</strong> drop the target y entirely and look for structure in X alone.</li>
  <li><strong>Chapter 13</strong> asks which features actually drove predictions.</li>
</ul>

<h2 id="exercises"><span class="num">07</span>Exercises &amp; Code</h2>
<div class="exercises">
  <ol>
    <li>Refit Box 1.2 using only <span class="mono">flipper_length_mm</span> as a predictor. Does test MSE improve or worsen relative to the three-predictor model? Explain why in one or two sentences.</li>
    <li>Compute the null-model MSE (predicting the training-set mean body mass for every test observation) and compare it to the fitted MSE from Box 1.2. By what percentage does the fitted model improve on the null model?</li>
    <li>Compute the null-model accuracy for species and compare it to Box 1.3's accuracy.</li>
    <li>Change the random seed in Box 1.1 to three different values, rerun Boxes 1.2–1.3, and report the range of MSE and accuracy you observe.</li>
    <li>(Extension, previews Chapter 4) Add bill depth's interaction with species to the regression in Box 1.2 and see whether test MSE improves.</li>
  </ol>
  <p style="margin-top:1rem;"><a href="Chapter01_Introduction/exercises_and_solutions.md">→ Solutions</a></p>
</div>

<div class="callout" style="margin-top:2rem;">
  <strong>Download:</strong> <a href="docs/ML_with_R_and_Python_Chapter1_Introduction.docx">Chapter 1 as Word (.docx)</a>
  · <a href="Chapter01_Introduction/">Chapter 1 code folder</a>
</div>
`;
