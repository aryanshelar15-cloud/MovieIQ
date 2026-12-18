
# MovieIQ - Movie Success Prediction

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import ast
import os

from scipy.stats import ttest_ind, chi2_contingency
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Welcome to MovieIQ!")

os.makedirs("assets", exist_ok=True)


# STEP 1: LOAD DATA

df = pd.read_csv("movies.csv")

print("\nFirst Five Movies:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Values:")
print(df.duplicated().sum())

print("\nSummary Statistics:")
print(df.describe())


# STEP 2: CLEAN DATA

print("\nZero Budget Values:", (df["budget"] == 0).sum())
print("Zero Revenue Values:", (df["revenue"] == 0).sum())

df = df.drop_duplicates()
df = df.dropna()

df = df[
    (df["budget"] > 0) &
    (df["revenue"] > 0) &
    (df["runtime"] > 0)
]

print("\nCleaned Data:")
print(df.shape)


# STEP 3: CREATE SUCCESS COLUMN

# Revenue greater than budget = Successful

df["success"] = (df["revenue"] > df["budget"]).astype(int)

print("\nSuccess Count:")
print(df["success"].value_counts())

print("\nSuccess Percentage:")
print(df["success"].value_counts(normalize=True) * 100)


# STEP 4: PROCESS MOVIE GENRES

df["genres"] = df["genres"].apply(
    lambda x: [g["name"] for g in ast.literal_eval(x)]
)

genre_data = df.explode("genres")

print("\nMovie Genres:")
print(df[["title", "genres"]].head())

print("\nGenre Frequency:")
print(genre_data["genres"].value_counts())


# STEP 5: BUDGET VS REVENUE GRAPH

plt.scatter(df["budget"], df["revenue"])
plt.xlabel("Budget")
plt.ylabel("Revenue")
plt.title("Budget vs Revenue")
plt.savefig("assets/budget_revenue.png")
plt.show()


# STEP 6: RATING GRAPH

plt.hist(df["vote_average"], bins=10)
plt.xlabel("Rating")
plt.ylabel("Number of Movies")
plt.title("Movie Rating Distribution")
plt.savefig("assets/rating.png")
plt.show()


# STEP 7: POPULARITY GRAPH

plt.scatter(df["popularity"], df["revenue"])
plt.xlabel("Popularity")
plt.ylabel("Revenue")
plt.title("Popularity vs Revenue")
plt.savefig("assets/popularity.png")
plt.show()


# STEP 8: SUCCESS GRAPH

df["success"].value_counts().plot(kind="bar")
plt.xlabel("Success (0 = No, 1 = Yes)")
plt.ylabel("Number of Movies")
plt.title("Successful vs Unsuccessful Movies")
plt.savefig("assets/success.png")
plt.show()


# STEP 9: GENRE ANALYSIS

genre_data["genres"].value_counts().plot(kind="bar")
plt.xlabel("Genre")
plt.ylabel("Number of Movies")
plt.title("Movies by Genre")
plt.savefig("assets/genre_frequency.png")
plt.show()

genre_success = genre_data.groupby("genres")["success"].mean() * 100

print("\nGenre Success Percentage:")
print(genre_success)

genre_success.plot(kind="bar")
plt.xlabel("Genre")
plt.ylabel("Success Percentage")
plt.title("Success Percentage by Genre")
plt.savefig("assets/genre_success.png")
plt.show()


# STEP 10: FEATURE COMPARISON

df.groupby("success")[
    ["popularity", "runtime", "vote_average"]
].mean().plot(kind="bar")

plt.title("Movie Features Comparison")
plt.savefig("assets/feature_comparison.png")
plt.show()


# STEP 11: CORRELATION HEATMAP

sns.heatmap(
    df[[
        "budget", "revenue", "popularity",
        "runtime", "vote_average", "success"
    ]].corr(),
    annot=True
)

plt.title("Correlation Heatmap")
plt.savefig("assets/heatmap.png")
plt.show()


# STEP 12: T-TEST

successful = df[df["success"] == 1]
unsuccessful = df[df["success"] == 0]

t_value, p_value = ttest_ind(
    successful["vote_average"],
    unsuccessful["vote_average"],
    equal_var=False
)

print("\nT-TEST")
print("Null Hypothesis: Average ratings are equal.")
print("P-value:", p_value)

if p_value < 0.05:
    print("Significant difference")
else:
    print("No significant difference")


# STEP 13: CHI-SQUARE TEST

genre_table = pd.crosstab(
    genre_data["genres"],
    genre_data["success"]
)

chi_value, p_value, dof, expected = chi2_contingency(genre_table)

print("\nCHI-SQUARE TEST")
print("Null Hypothesis: Genre and success are independent.")
print("P-value:", p_value)

if p_value < 0.05:
    print("Significant relationship")
else:
    print("No significant relationship")


# STEP 14: RANDOM FOREST MODEL

X = df[[
    "budget",
    "popularity",
    "runtime",
    "vote_average"
]]

y = df["success"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

prediction = model.predict(X_test)


# STEP 15: MODEL RESULTS

print("\nMODEL ACCURACY:")
print(accuracy_score(y_test, prediction))

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    prediction,
    target_names=["Unsuccessful", "Successful"],
    zero_division=0
))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, prediction))


# STEP 16: FEATURE IMPORTANCE

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

print("\nFEATURE IMPORTANCE:")
print(importance.sort_values(ascending=False))

importance.sort_values().plot(kind="barh")
plt.title("Feature Importance")
plt.savefig("assets/feature_importance.png")
plt.show()


# STEP 17: SAVE MODEL

joblib.dump(model, "movie_success_model.pkl")

print("\nModel Saved Successfully!")
print("Charts Saved in Assets Folder!")
print("MovieIQ Project Completed!")
