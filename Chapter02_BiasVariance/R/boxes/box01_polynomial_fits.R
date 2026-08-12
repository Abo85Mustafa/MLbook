# Chapter 2 — Box 2.1
# Fit polynomial regressions of degrees 1, 3, 9, 15 predicting
# body_mass_g from flipper_length_mm alone. Record train and test MSE
# so we can see the bias-variance trade-off directly.

library(palmerpenguins)
library(dplyr)

df <- penguins %>% na.omit()

set.seed(1)
idx   <- sample(nrow(df), 0.75 * nrow(df))
train <- df[idx, ]
test  <- df[-idx, ]

degrees <- c(1, 3, 9, 15)
results <- data.frame()

for (d in degrees) {
  fit <- lm(body_mass_g ~ poly(flipper_length_mm, d), data = train)
  train_mse <- mean(residuals(fit)^2)
  test_mse  <- mean((test$body_mass_g - predict(fit, test))^2)
  results <- rbind(
    results,
    data.frame(degree = d, train = train_mse, test = test_mse)
  )
}

print(results)
cat("\nBest degree by test MSE:",
    results$degree[which.min(results$test)], "\n")
