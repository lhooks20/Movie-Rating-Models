# Libraries
library(ggplot2)
library(dplyr)
library(cluster)
library(caret)  
library(ggfortify)  
library(corrplot)  

movies <- read.csv("data/raw/movies.csv")

# Pre-Processing
movies_clean <- na.omit(movies %>% select(name, genre, score, votes, budget, gross, runtime))

# Gets genre as a factor
movies_clean$genre <- as.factor(movies_clean$genre)

# Standardizes numerical features
movies_clean_scaled <- movies_clean %>%
  mutate(across(c(score, votes, budget, gross, runtime), scale))

# Applys K-means clustering (5 clusters)
set.seed(42)
kmeans_result <- kmeans(movies_clean_scaled[, c("votes", "budget", "gross", "runtime")], centers = 5)

# Adds cluster information to dataset
movies_clean$cluster <- as.factor(kmeans_result$cluster)

# PCA 
pca_result <- prcomp(movies_clean_scaled[, c("votes", "budget", "gross", "runtime")])
autoplot(pca_result, data = movies_clean, colour = 'cluster') +
  ggtitle('K-Means Clustering of Movies (PCA Projection)') +
  theme_minimal()

# Correlation matrix of numerical features
corr_matrix <- cor(movies_clean[, c("score", "votes", "budget", "gross", "runtime")])
corrplot(corr_matrix, method = "color", tl.col = "black", tl.srt = 45, title = "Correlation Matrix of Movie Features")

# Prep data for regression
movies_regression <- movies_clean %>%
  select(name, score, votes, budget, gross, runtime, cluster)  # Include relevant features

# Splits data (80-20)
set.seed(123)
train_index <- createDataPartition(movies_regression$score, p = 0.8, list = FALSE)
train_data <- movies_regression[train_index, ]
test_data <- movies_regression[-train_index, ]

# Trains regression model
model <- train(score ~ votes + budget + gross + runtime + cluster,
               data = train_data, method = "lm")

summary(model)

# Prediction
predictions <- predict(model, test_data)

# RMSE
rmse <- sqrt(mean((predictions - test_data$score)^2))
print(paste("RMSE:", rmse))


