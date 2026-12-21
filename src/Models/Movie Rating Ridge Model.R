# Libraries
library(tidyverse)
library(glmnet)

movies <- read.csv("data/raw/movies.csv")

# Pre-Processing
movies <- na.omit(movies)

# identify important features
linear_model <- lm(score ~ budget + gross + runtime, data = movies)
summary(linear_model)

# Selects features based on significance
X <- movies %>% select(budget, gross)
y <- movies$score

# Split (80-20)
set.seed(42)
train_indices <- sample(1:nrow(X), size = 0.8 * nrow(X))
X_train <- as.matrix(X[train_indices, ])
X_test <- as.matrix(X[-train_indices, ])
y_train <- y[train_indices]
y_test <- y[-train_indices]

# Ridge regression
ridge_model <- glmnet(X_train, y_train, alpha = 0)

# Cross-validation
cv_model <- cv.glmnet(X_train, y_train, alpha = 0)
best_lambda <- cv_model$lambda.min

# Predictions
y_pred <- predict(ridge_model, s = best_lambda, newx = X_test)

# MSE and R2
mse <- mean((y_test - y_pred)^2)
r2 <- 1 - sum((y_test - y_pred)^2) / sum((y_test - mean(y_test))^2)

# RMSE
rmse <- sqrt(mse)
print(paste("RMSE:", rmse))

# Output
cat("Mean Squared Error:", mse, "\n")
cat("R-squared:", r2, "\n")

# Coefficient path plot
plot(ridge_model, xvar = "lambda", label = TRUE)
title("Coefficient Path Plot for Ridge Regression")

# Cross-validation error plot
plot(cv_model)
title("Cross-Validation Error Plot for Ridge Regression")
abline(v = log(best_lambda), col = "red", lty = 2)  # lambda line

