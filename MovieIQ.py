
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import ast
from scipy.stats import ttest_ind, chi2_contingency

st.title("MovieIQ - Movie Success Prediction")

# Load data and model
df = pd.read_csv("movies.csv")
model = joblib.load("movie_success_model.pkl")

# Clean data
df = df.dropna().drop_duplicates()
df = df[(df["budget"] > 0) & (df["revenue"] > 0) & (df["runtime"] > 0)]

# Create success column
df["success"] = (df["revenue"] > df["budget"]).astype(int)

# Process genres
df["genres"] = df["genres"].apply(
    lambda x: [g["name"] for g in ast.literal_eval(x)]
)

# Sidebar filters
st.sidebar.header("Filters")

genre = st.sidebar.selectbox(
    "Genre", ["All"] + sorted(set(sum(df["genres"].tolist(), [])))
)

rating = st.sidebar.slider("Minimum Rating", 3.0, 9.0, 3.0)

filtered = df[df["vote_average"] >= rating]

if genre != "All":
    filtered = filtered[filtered["genres"].apply(lambda x: genre in x)]

st.write("Total Movies:", len(filtered))
st.dataframe(filtered.head())

# Charts
st.header("Movie Analysis")

fig, ax = plt.subplots()
ax.scatter(filtered["budget"], filtered["revenue"])
ax.set_xlabel("Budget")
ax.set_ylabel("Revenue")
st.pyplot(fig)

fig, ax = plt.subplots()
ax.hist(filtered["vote_average"], bins=10)
ax.set_title("Movie Rating Distribution")
st.pyplot(fig)

fig, ax = plt.subplots()
filtered["success"].value_counts().plot(kind="bar", ax=ax)
ax.set_title("Movie Success")
st.pyplot(fig)

# Statistical tests
st.header("Statistical Tests")

success = filtered[filtered["success"] == 1]
failure = filtered[filtered["success"] == 0]

if len(success) > 1 and len(failure) > 1:
    t, p = ttest_ind(success["vote_average"], failure["vote_average"])
    st.write("T-test P-value:", p)

genre_data = filtered.explode("genres")
table = pd.crosstab(genre_data["genres"], genre_data["success"])

if table.shape[0] > 1 and table.shape[1] > 1:
    chi, p, dof, expected = chi2_contingency(table)
    st.write("Chi-square P-value:", p)

# Prediction
st.header("Predict Movie Success")

budget = st.number_input("Budget", min_value=1, value=100000000)
popularity = st.number_input("Popularity", min_value=0.0, value=50.0)
runtime = st.number_input("Runtime", min_value=1, value=120)
rating = st.number_input("Rating", min_value=0.0, max_value=10.0, value=6.0)

if st.button("Predict"):
    movie = pd.DataFrame(
        [[budget, popularity, runtime, rating]],
        columns=["budget", "popularity", "runtime", "vote_average"]
    )

    result = model.predict(movie)

    if result[0] == 1:
        st.success("Successful Movie")
    else:
        st.error("Unsuccessful Movie")
