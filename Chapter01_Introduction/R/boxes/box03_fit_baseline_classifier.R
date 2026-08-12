# Chapter 1 — Box 1.3
# Fit a baseline decision tree classifier on the training split
# and score by accuracy on the held-out test split.

source("Chapter01_Introduction/R/boxes/box01_load_split_inspect.R")
library(rpart)

tree <- rpart(
  species ~ bill_length_mm + bill_depth_mm + flipper_length_mm,
  data = train, method = "class"
)

pred <- predict(tree, test, type = "class")
acc  <- mean(pred == test$species)

cat("Test accuracy:", round(acc, 3), "\n")

# Null-model comparison — predict the majority training-set class
majority <- names(sort(table(train$species), decreasing = TRUE))[1]
null_acc <- mean(test$species == majority)
cat("Null accuracy:", round(null_acc, 3), "\n")

# Confusion matrix
print(table(predicted = pred, actual = test$species))
