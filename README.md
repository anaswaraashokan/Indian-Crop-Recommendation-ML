# 🌱 Indian Crop Recommendation System

## 📌 Project Overview

The Indian Crop Recommendation System is a Machine Learning project that recommends suitable crops based on soil nutrients, weather conditions, and geographical location.

The project uses the **K-Nearest Neighbors (KNN)** algorithm to predict suitable crops and provides an interactive web interface developed using Streamlit.

## 🎯 Project Objectives

- Recommend suitable crops based on agricultural parameters.
- Analyze soil nutrients and environmental conditions.
- Provide an interactive interface for crop prediction.
- Store prediction history using MySQL.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Machine Learning:** K-Nearest Neighbors (KNN)
- **Libraries:** Pandas, NumPy, Scikit-learn
- **Web Framework:** Streamlit
- **Database:** MySQL
- **Development Environment:** PyCharm, Jupyter Notebook

## 📊 Dataset Features

The model uses the following input features:

| Feature | Description |
|---|---|
| N_SOIL | Nitrogen content |
| P_SOIL | Phosphorus content |
| K_SOIL | Potassium content |
| TEMPERATURE | Temperature |
| HUMIDITY | Humidity |
| ph | Soil pH value |
| RAINFALL | Rainfall |
| STATE | Indian state |

**Target Variable:** CROP

## 🤖 Machine Learning Workflow

1. Data collection
2. Data preprocessing
3. Exploratory Data Analysis (EDA)
4. Categorical feature encoding
5. Feature scaling using StandardScaler
6. Model training using KNN
7. Model evaluation
8. Saving the trained model and preprocessing objects

## ✨ Application Features

- Interactive Streamlit interface.
- Input fields for soil and environmental parameters.
- State selection.
- Real-time crop recommendations.
- MySQL integration for storing prediction history.
- Agriculture-themed user interface.

## 📁 Project Structure

```text
Indian-Crop-Recommendation/
│
├── Indian_Crop_Recommendation.ipynb
├── app.py
├── crop.py
├── bg.jpg
├── indiancrop_dataset.csv
├── knn2_crop.sav
├── scaler2_crop.sav
├── feature_columns2.sav
├── label_encoder_crop2.sav
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

**Step 1: Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**Step 2: Navigate to the project folder**

```bash
cd Indian-Crop-Recommendation
```

**Step 3: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 4: Run the Streamlit application**

```bash
streamlit run app.py
```

## 🌿 Application Output

The application accepts agricultural parameters and displays a suitable crop recommendation based on the trained KNN model.

## 🚀 Future Enhancements

- Deploy the application online.
- Improve model performance.
- Add more agricultural datasets.
- Provide detailed crop information and farming recommendations.

## 👩‍💻 Author

**Anaswara Ashokan**

Machine Learning | Python | Data Science
