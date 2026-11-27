# 🌱 Indian Crop Recommendation Using Machine Learning

## 📌 Project Overview

This project uses Machine Learning to recommend suitable crops based on agricultural and environmental parameters.

The project implements the K-Nearest Neighbors (KNN) classification algorithm to predict the most suitable crop.

## 🎯 Objective

The objective of this project is to build a machine learning model that can recommend crops based on:

- Soil Nitrogen
- Soil Phosphorus
- Soil Potassium
- Temperature
- Humidity
- Soil pH
- Rainfall
- State

## 📊 Dataset

The dataset contains agricultural and environmental information used for crop recommendation.

### Features

| Feature | Description |
|---|---|
| N_SOIL | Nitrogen content in soil |
| P_SOIL | Phosphorus content in soil |
| K_SOIL | Potassium content in soil |
| TEMPERATURE | Temperature |
| HUMIDITY | Humidity |
| ph | Soil pH |
| RAINFALL | Rainfall |
| STATE | State |
| CROP | Target crop |

## 🔄 Machine Learning Workflow

1. Data Loading
2. Data Understanding
3. Data Cleaning
4. Exploratory Data Analysis
5. Categorical Encoding
6. Train-Test Split
7. Feature Scaling
8. KNN Model Training
9. Model Evaluation
10. Confusion Matrix

## 🤖 Machine Learning Model

### K-Nearest Neighbors (KNN)

KNN is a supervised machine learning classification algorithm that predicts the class of a new data point based on the classes of its nearest neighbors.

The model was trained using:

```python
KNeighborsClassifier(n_neighbors=5)

## 📈 Results

The KNN model achieved a test accuracy of **98.33%**.

The model was evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
