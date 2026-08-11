# Chapter 1 — Box 1.1
# Load Palmer Penguins, drop rows with any missing values,
# and produce a reproducible 75/25 train/test split.

library(palmerpenguins)
library(dplyr)

df <- penguins %>% na.omit()

set.seed(1)
n <- nrow(df)
train_idx <- sample(n, size = 0.75 * n)
train <- df[train_idx, ]
test  <- df[-train_idx, ]

cat("Train rows:", nrow(train), "\n")
cat("Test  rows:", nrow(test),  "\n")

# Quick inspection
str(train)
summary(train$body_mass_g)
table(train$species)
