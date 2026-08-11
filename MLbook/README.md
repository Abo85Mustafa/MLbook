# Machine Learning with R and Python

Companion textbook and website for **Machine Learning with R and Python — Fit, Generalize, Explain** by Yousif Alyousifi.

Modeled on [regressionbook.com](https://regressionbook.com/) — every chapter follows the same reading structure: guide, core concepts, methods and formulas, empirical case, diagnostics, extensions, and exercises with paired R and Python code.

## The site

The site is a static build hosted on GitHub Pages. Open `index.html` locally, or once deployed visit `https://abo85mustafa.github.io/MLbook/`.

- `index.html` — landing page
- `study.html` — chapter browser
- `chapter.html?chapter=NN` — chapter reader (loads content from `chapters/chNN.js`)
- `code.html` — code index
- `slides.html` — downloadable PowerPoint decks (coming)
- `course.html` — video lectures (coming)
- `quizzes.html` — chapter quizzes (coming)

## Table of contents

**Part I — Foundations**
1. Introduction: the ML question, data, and workflow
2. Bias, variance, and overfitting
3. Resampling and evaluation

**Part II — Linear & regularized methods**
4. Linear and polynomial regression
5. Regularization: Ridge, Lasso, Elastic Net
6. Logistic regression and classification

**Part III — Flexible & tree-based methods**
7. Trees, bagging, random forests
8. Gradient boosting (XGBoost, LightGBM, CatBoost)
9. Support vector machines
10. Neural networks and deep learning basics

**Part IV — Unsupervised learning & synthesis**
11. Clustering
12. Dimensionality reduction
13. Interpretability
14. Workflow, reproducibility, capstone case studies

## Running the code

Each chapter has an `R/boxes/` and a `python/boxes/` folder containing the paired code from the book's code boxes.

**Python:**
```bash
cd Chapter01_Introduction/python/boxes
pip install palmerpenguins scikit-learn statsmodels pandas numpy
python box01_load_split_inspect.py
python box02_fit_baseline_regression.py
python box03_fit_baseline_classifier.py
```

**R:**
```r
install.packages(c("palmerpenguins", "dplyr", "rpart"))
setwd("<repo root>")
source("Chapter01_Introduction/R/boxes/box02_fit_baseline_regression.R")
source("Chapter01_Introduction/R/boxes/box03_fit_baseline_classifier.R")
```

## Repo layout

```
MLbook/
├── index.html, study.html, chapter.html, code.html
├── assets/css/main.css
├── chapters/                        # chapter content as JS modules
│   └── ch01.js
├── ChapterNN_Name/
│   ├── R/boxes/                     # paired R code boxes
│   ├── python/boxes/                # paired Python code boxes
│   ├── notebooks/                   # runnable notebooks (optional)
│   ├── slides/                      # downloadable PowerPoint (Phase 4)
│   └── exercises_and_solutions.md
├── docs/                            # Word doc chapter downloads
└── README.md
```

## Deploying to GitHub Pages

1. Push this repo to `github.com/<user>/MLbook`
2. Repo → Settings → Pages → Source: `main` branch, root
3. Site publishes at `https://<user>.github.io/MLbook/`
4. Custom domain (later): add a `CNAME` file with the domain and configure DNS

## License

MIT (site + code). Textbook content © Yousif Alyousifi.
