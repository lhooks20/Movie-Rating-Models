# Libraries
library(ggplot2)
library(dplyr)
library(caret)
library(xgboost)  
library(data.table) 

movies <- read.csv("data/raw/movies.csv")

# Selects features and handles missing data
movies_clean <- na.omit(movies %>% select(name, genre, score, votes, budget, gross, runtime))

# genre as factor
movies_clean$genre <- as.factor(movies_clean$genre)

# Standardize numerical features
movies_clean_scaled <- movies_clean %>%
  mutate(across(c(score, votes, budget, gross, runtime), scale))

# Convert categorical variables to numeric using one-hot encoding
movies_dummies <- dummyVars(" ~ .", data = movies_clean)
movies_encoded <- predict(movies_dummies, newdata = movies_clean)

movies_final <- as.data.frame(movies_encoded)

# Split data (80 - 20)
set.seed(123)
train_index <- createDataPartition(movies_clean$score, p = 0.8, list = FALSE)

train_data <- movies_final[train_index, ]
test_data <- movies_final[-train_index, ]

# Target Variable (Score)
train_labels <- movies_clean$score[train_index]
test_labels <- movies_clean$score[-train_index]

# DMatrix
dtrain <- xgb.DMatrix(data = as.matrix(train_data), label = train_labels)


#########################
# Hyperparameter tuning #
#########################
hyper_perm_tune <- NULL

# Set seed for reproducibility
set.seed(50)

# Define hyperparameters
param <- list(
  objective           = "reg:squarederror",  # Updated from "reg:linear"
  gamma               = 0,
  booster             = "gbtree",
  eval_metric         = "rmse",
  eta                 = 0.001,
  max_depth           = 40,
  min_child_weight    = 60,
  subsample           = 0.9,
  colsample_bytree    = 1.0,
  tree_method         = 'hist'
)

# Perform cross-validation
cv_model <- xgb.cv(
  params = param,
  nfold = 5,
  nrounds = 10000,
  missing = NA,
  data = dtrain,
  print_every_n = 100,
  early_stopping_rounds = 10
)


# Extract the best iteration and test error
best_ntrees <- cv_model$best_iteration
new_row <- data.table(t(param))
new_row$best_ntrees <- best_ntrees
test_error <- unclass(cv_model)$evaluation_log[best_ntrees,]$test_rmse_mean
new_row$test_error <- test_error
hyper_perm_tune <- rbind(new_row, hyper_perm_tune)

# hyperparameter results
print(hyper_perm_tune)

# Train XGBoost model
final_model <- xgboost(
  data = as.matrix(train_data),
  label = train_labels,
  nrounds = best_ntrees,
  params = param,
  verbose = 0
)

# Predictions on test data
predictions <- predict(final_model, as.matrix(test_data))

# RMSE
rmse <- sqrt(mean((predictions - test_labels)^2))
print(paste("RMSE:", rmse))



# Numeric Cols
numeric_columns <- movies_clean %>% select_if(is.numeric)

# Correlation matrix
cor_matrix <- cor(numeric_columns, use = "complete.obs")

# Most correlated features excluding votes
cor_with_score <- cor_matrix["score", ]
cor_with_score <- cor_with_score[names(cor_with_score) != "votes"]

# Most correlated feature
most_correlated_feature <- names(sort(abs(cor_with_score), decreasing = TRUE)[1])

# Generate ordered list of features correlated with the most correlated feature
ordered_correlated_list <- sort(abs(cor_matrix[most_correlated_feature, ]), decreasing = TRUE)

# Display
most_correlated_feature
ordered_correlated_list

# Graph for correlations w/out score
ordered_correlated_list <- ordered_correlated_list[names(ordered_correlated_list) != "score"]

# Correlated list to data frame
cor_df <- data.frame(
  Feature = names(ordered_correlated_list),
  Correlation = ordered_correlated_list
)

# Plot correlations
ggplot(cor_df, aes(x = reorder(Feature, Correlation), y = Correlation)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() +
  labs(
    title = paste("Correlations with", most_correlated_feature),
    x = "Features",
    y = "Correlation Coefficient"
  ) +
  theme_minimal()
