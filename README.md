# MovieIQ – Movie Success Prediction

## Project Overview
MovieIQ is a Python-based data analysis and machine learning project that predicts whether a movie will be successful based on its budget, popularity, runtime, and audience rating.

A movie is considered successful when its revenue is greater than its budget.

## Objectives
- Analyze movie data using Python.
- Explore relationships between movie features.
- Perform statistical testing.
- Build a machine learning model to predict movie success.
- Display analysis and predictions using Streamlit.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- Streamlit
- Joblib

## Project Structure

```text
MovieIQ/
│
├── assets/
│   ├── budget_revenue.png
│   ├── feature_comparison.png
│   ├── feature_importance.png
│   ├── genre_frequency.png
│   ├── genre_success.png
│   ├── heatmap.png
│   ├── popularity.png
│   ├── rating.png
│   └── success.png
│
├── main.py
├── MovieIQ.py
├── movies.csv
├── movie_success_model.pkl
├── requirements.txt
└── README.md
```

## Features
- Movie data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Genre-wise movie analysis.
- Statistical testing using t-test and chi-square test.
- Random Forest classification model.
- Movie success prediction.
- Interactive Streamlit dashboard.

## Machine Learning Model
A Random Forest Classifier is used to predict movie success.

**Model Accuracy:** 73.5%

The model uses:
- Budget
- Popularity
- Runtime
- Vote Average

Revenue is excluded from the model input to avoid target leakage.

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/aryanshelar15-cloud/MovieIQ.git
```

2. Open the project folder:

```bash
cd MovieIQ
```

3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Run the data analysis and model training:

```bash
python main.py
```

5. Run the Streamlit dashboard:

```bash
streamlit run MovieIQ.py
```

## Project Results
- Total movies analyzed: 2,000
- Successful movies: 1,614
- Unsuccessful movies: 386
- Model accuracy: 73.5%

Note: The dataset is imbalanced, and the model has limited performance in identifying unsuccessful movies. Accuracy alone does not represent the model's overall performance.

## Future Improvements
- Improve prediction performance for unsuccessful movies.
- Use a larger and more diverse movie dataset.
- Add more relevant movie features.
- Improve the machine learning model.

## Author
**Aryan Shelar**

GitHub: https://github.com/aryanshelar15-cloud
