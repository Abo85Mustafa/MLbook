# Chapter 2 — Box 2.2
# Plot training and test MSE against polynomial degree —
# the bias-variance trade-off made visible.

source("Chapter02_BiasVariance/R/boxes/box01_polynomial_fits.R")

library(ggplot2)
library(tidyr)

long <- pivot_longer(results, cols = c(train, test),
                     names_to = "split", values_to = "mse")

p <- ggplot(long, aes(x = degree, y = mse, colour = split)) +
  geom_line(size = 1) +
  geom_point(size = 3) +
  scale_x_continuous(breaks = degrees) +
  labs(x = "Polynomial degree",
       y = expression(MSE ~ (g^2)),
       title = "Bias-variance trade-off",
       subtitle = "Palmer Penguins: body mass ~ flipper length") +
  theme_minimal(base_size = 13)

print(p)
ggsave("Chapter02_BiasVariance/R/boxes/bias_variance.png",
       plot = p, width = 7, height = 4.5, dpi = 150)
