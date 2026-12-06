import os
import glob
import json
import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from mlxtend.frequent_patterns import apriori, association_rules
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")

TITLE = "Weather of US airports: climate, patterns, forecast and stations"
DATASET = ("NOAA Global Summary of the Day (GSOD): daily weather of 3 US airport stations "
           "(Chicago, Los Angeles, Miami), 2000-2024")
TEAM = "NALLET--PANG Jolan, THEBAUD-PERRIER Tony, DOSSA Cécilia Sessi, KADJI DIFFO Einstein"
DEFINITION_CELLS = ("# Function", "# Missing-value codes", "# Names of the months",
                    "# Items of query 2", "# The 7 climate indicators")


# Function to load the functions of the notebook into this script
# Input: path of the notebook
# Output: none (the functions and constants of the notebook become usable here)
def load_notebook_functions(path="main.ipynb"):
    with open(path, encoding="utf-8") as f:
        notebook = json.load(f)
    for cell in notebook["cells"]:
        code = "".join(cell["source"])
        if cell["cell_type"] == "code" and code.startswith(DEFINITION_CELLS):
            exec(code, globals())


load_notebook_functions()


# Function to load and clean the data only once (Streamlit keeps the result in memory)
# Input: none (reads the csv files of the data folder)
# Output: cleaned DataFrame (output of clean_data)
@st.cache_data
def get_clean_data():
    return clean_data(load_data("data"))


# Function to get the association rules of one city, kept in memory (query 2)
# Input: city name, minimal support
# Output: DataFrame of the rules (output of mine_rules)
@st.cache_data
def get_rules(city, min_support):
    clean = get_clean_data()
    return mine_rules(make_baskets(clean[clean["CITY"] == city]), min_support=min_support)


# Function to get the results of the long computations, kept in memory (queries 2, 3, 4)
# Input: none
# Output: (support curve, forecast metrics, forecasts, climate profile, profile with groups, silhouettes)
@st.cache_data
def get_results():
    clean = get_clean_data()
    curve = support_curve(clean, [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2])
    metrics, forecasts = forecast_monthly_temperature(clean)
    profile = station_indicators(clean)
    clustered, scores = cluster_stations(profile)
    return curve, metrics, forecasts, profile, clustered, scores


# Function to write a city name in a readable way ("los_angeles" -> "Los Angeles")
# Input: city name as in the CITY column
# Output: readable name
def nice_name(city):
    return city.replace("_", " ").title()


st.set_page_config(page_title="GSOD weather dashboard", layout="wide")
st.title(TITLE)
st.markdown(f"**Dataset:** {DATASET}  \n**Team:** {TEAM}")

clean = get_clean_data()
cities = sorted(clean["CITY"].unique())
curve, metrics, forecasts, profile, clustered, scores = get_results()
tab1, tab2, tab3, tab4 = st.tabs(["Query 1 - Climate", "Query 2 - Patterns",
                                  "Query 3 - Forecast", "Query 4 - Stations"])

with tab1:
    st.subheader("How do the temperature and the rain change during the year in each city?")
    st.markdown("Daily rows grouped by city and month, over 2000-2024. The rain of a month is the total "
                "of the month, averaged over the 25 years.")
    monthly_climate = query_monthly_climate(clean)
    st.plotly_chart(plot_monthly_temperature(monthly_climate))
    st.plotly_chart(plot_monthly_rain(monthly_climate))
    st.plotly_chart(plot_monthly_record_high(monthly_climate))
    with st.expander("Table of the 3 indicators"):
        st.dataframe(monthly_climate, hide_index=True)

with tab2:
    st.subheader("Which conditions often appear together on the same day?")
    st.markdown("One basket per day; rules *conditions -> FOG, RAIN or THUNDER* with confidence >= 50 % "
                "and lift >= 1.3, mined separately in each city. Lift = how many times more likely the "
                "event is when the conditions are true.")
    col1, col2, col3 = st.columns(3)
    city = col1.selectbox("City", cities, format_func=nice_name, key="city_rules")
    min_support = col2.slider("Minimal support", 0.02, 0.10, 0.03, 0.01)
    show_all = col3.checkbox("Also show the normal and redundant rules")
    rules = get_rules(city, min_support)
    if not show_all:
        rules = rules[rules["TYPE"] == "kept"]
    if rules.empty:
        st.info(f"No rule for {nice_name(city)} with these thresholds "
                "(in Los Angeles thunder is too rare and the rules found are only obvious ones).")
    else:
        st.dataframe(rules[["RULE", "support", "confidence", "lift", "TYPE"]], hide_index=True)
    st.plotly_chart(plot_event_months(clean))
    st.plotly_chart(plot_support_curve(curve))

with tab3:
    st.subheader("Can we forecast the monthly mean temperature over the next 24 months?")
    st.markdown("Three models are trained on 2000-2022 and tested on 2023-2024; the one with the lowest "
                "MAE is refitted on 2000-2024 and forecasts 2025-2026.")
    st.dataframe(metrics.round({"MAE_C": 2, "RMSE_C": 2}), hide_index=True)
    first_year = st.slider("First year shown on the graph", 2000, 2024, 2020)
    st.plotly_chart(plot_monthly_temperature_forecasts(clean, forecasts, start=f"{first_year}-01-01"))

with tab4:
    st.subheader("Which stations have the same climate, and where are they?")
    st.markdown("7 standardized climate indicators, K-Means, number of groups chosen with the silhouette "
                "score.")
    st.metric("Silhouette score of the groups kept", f"{scores['silhouette'].max():.2f}",
              help="Above 0.5 the groups are well separated; close to 0 they are not meaningful.")
    if len(profile) <= 3:
        st.warning("With only 3 stations, only k = 2 can be tested: the groups are only an example.")
    st.plotly_chart(plot_climate_profile(profile))
    st.plotly_chart(plot_station_distances(profile))
    st.plotly_chart(plot_climate_map(clustered))
    st.dataframe(describe_clusters(clustered))
