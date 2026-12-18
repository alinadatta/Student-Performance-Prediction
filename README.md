# Student Performance Prediction | Machine Learning

## Project Overview

This project uses machine learning classification algorithms to predict students' academic performance based on academic, demographic and behavioural factors.

The objective is to identify patterns in student data and classify students into three performance categories: Low, Medium and High.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Google Colab

## Dataset

The project uses the Student Performance Dataset, containing information about students' demographic backgrounds, family characteristics, study habits, social activities and academic performance.

- Total records: 395
- Original features: 33
- Input features used: 30
- Target variable: Performance
- Target categories: Low, Medium and High

The final grade (G3) was used to derive the target variable and excluded from the input features to avoid target leakage.

## Project Workflow

1. Data Collection and Loading
2. Data Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Selection using SelectKBest and ANOVA F-test
5. Model Training and Comparison
6. Hyperparameter Tuning using GridSearchCV
7. Model Evaluation
8. Final Model Selection
9. Saving the Trained Model

## Machine Learning Algorithms

The following classification algorithms were implemented and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)

## Model Evaluation

The models were evaluated using:

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion Matrix

### Final Model: Logistic Regression

| Metric | Score |
|---|---:|
| Accuracy | 50.63% |
| Macro F1-score | 0.5011 |
| Balanced Accuracy | 52.9% |

Logistic Regression was selected as the final model based on its performance on the test dataset.

Hyperparameter tuning with 5-fold stratified cross-validation identified Random Forest as the best tuned model, with a cross-validation Macro F1-score of 0.5053. However, its test performance was lower than that of the original Logistic Regression model.

## Repository Structure

```text
Student-Performance-Prediction/
│
├── dataset/
│   └── student-mat.csv
│
├── notebooks/
│   └── student_performance_prediction.ipynb
│
├── models/
│   └── student_performance_model.pkl
│
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run

1. Clone this repository:

   ```bash
   git clone https://github.com/alinadatta/Student-Performance-Prediction.git
   ```

2. Navigate to the project directory:

   ```bash
   cd Student-Performance-Prediction
   ```

3. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Open the Jupyter Notebook or upload it to Google Colab.

5. Run the notebook cells to explore the dataset, train the models and evaluate their performance.

## Model Usage

The trained model is saved as a Joblib file:

`models/student_performance_model.pkl`

It contains the preprocessing, feature selection and classification pipeline required to make predictions on new student records.

## Limitations

- The dataset contains only 395 student records.
- The model's predictive performance is moderate.
- The dataset represents a specific educational context and may not generalize to other institutions.
- Predictions should not be treated as definitive assessments of student ability.

## Future Improvements

- Experiment with additional classification algorithms.
- Improve model performance through further feature engineering.
- Explore class imbalance handling techniques.
- Develop an interactive web application for student performance prediction.

## Author

**Alina Datta**

GitHub: https://github.com/alinadatta
