# Chapter 1 — Box 1.2
# Fit a baseline linear regression on the training split
# and score by MSE on the held-out test split.

source("Chapter01_Introduction/R/boxes/box01_load_split_inspect.R")

fit <- lm(
  body_mass_g ~ bill_length_mm + bill_depth_mm + flipper_length_mm,
  data = train
)

summary(fit)

pred <- predict(fit, newdata = test)
mse  <- mean((test$body_mass_g - pred)^2)
rmse <- sqrt(mse)

cat("Test MSE :", round(mse,  2), "\n")
cat("Test RMSE:", round(rmse, 2), "grams\n")

# Null-model comparison — predict the training-set mean for every test obs
null_pred <- mean(train$body_mass_g)
null_mse  <- mean((test$body_mass_g - null_pred)^2)
cat("Null MSE :", round(null_mse, 2), "\n")
cat("Improvement over null:", round(100 * (1 - mse / null_mse), 1), "%\n")
