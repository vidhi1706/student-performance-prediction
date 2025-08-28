# student-performance-prediction
A machine learning project that predicts whether a student will pass or fail based on academic, demographic, and behavioral data. Built using Python and scikit-learn with a Random Forest classifier, achieving ~80% accuracy. Includes data preprocessing, feature importance analysis, and evaluation using real-world data from the UCI ML Repository.
# 🎓 Student Performance Prediction with Machine Learning

This project uses a machine learning model to predict whether a student will pass or fail based on their background, study habits, and school-related data.

## 📁 Dataset
- Source: [UCI Student Performance Data](https://archive.ics.uci.edu/ml/datasets/student+performance)
- File used: `student-mat.csv` (Mathematics students)

## 🧰 Tools & Technologies
- Python
- pandas, numpy
- seaborn, matplotlib
- scikit-learn (Random Forest, LabelEncoder, metrics)

## 🚀 What This Project Does
- Loads and cleans student data
- Labels students as Pass (>=10) or Fail (<10)
- Encodes categorical variables
- Trains a Random Forest model to predict performance
- Evaluates model using accuracy and classification report
- Analyzes top features that influence success

## 🧠 Key Results
- **Accuracy:** ~80%
- **Top Features:** failures, studytime, absences, higher education interest

## 📈 Feature Importance Visualization

![Feature Importance](feature_importance.png)

## 📦 Folder Structure

