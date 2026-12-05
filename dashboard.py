import pandas as pd
import plotly.express as px
import streamlit as st
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

TITLE = "Weather of US airports: climate, patterns, forecast and stations"
DATASET = "NOAA Global Summary of the Day (GSOD), 3 US airport stations (Miami, Los Angeles, Chicago), 2000-2024"
TEAM = "NALLET--PANG Jolan, THEBAUD-PERRIER Tony, DOSSA Cécilia Sessi, KADJI DIFFO Einstein"
CITIES = ["miami", "los_angeles", "chicago"]
EVENTS = ["FOG", "RAIN", "SNOW", "HAIL", "THUNDER", "TORNADO"]



@st.cache_data
def load_data():
    tables = []
    for city in CITIES:
        df = pd.read_csv(f"data/{city}.csv", dtype={"FRSHTT": str})
        df["CITY"] = city
        tables.append(df)
    df = pd.concat(tables, ignore_index=True)
    df["DATE"] = pd.to_datetime(df["DATE"])
    df["YEAR"] = df["DATE"].dt.year
    df["MONTH"] = df["DATE"].dt.month
    # missing values are coded with 9999.9 / 999.9 / 99.99
    df["TEMP"] = df["TEMP"].replace(9999.9, None)
    df["PRCP"] = df["PRCP"].replace(99.99, None)
    for col in ["VISIB", "WDSP"]:
        df[col] = df[col].replace(999.9, None)
    df["SLP"] = df["SLP"].replace(9999.9, None)
    # units: Fahrenheit -> Celsius, inches -> mm
    df["TEMP_C"] = (df["TEMP"] - 32) * 5 / 9
    df["RAIN_MM"] = df["PRCP"] * 25.4
    # FRSHTT is 6 characters of 0/1: Fog, Rain, Snow, Hail, Thunder, Tornado
    flags = df["FRSHTT"].str.zfill(6)
    for i, name in enumerate(EVENTS):
        df[name] = flags.str[i] == "1"
    return df


# Function for query 1 (grouping): mean temperature and mean rain per city and month
# Input: cleaned DataFrame
# Output: table with CITY, MONTH, mean_temp_c, avg_monthly_rain_mm
def query_1(df):
    temp = df.groupby(["CITY", "MONTH"])["TEMP_C"].mean()
    # total rain of each month of each year, then the mean over the years
    rain = df.groupby(["CITY", "YEAR", "MONTH"])["RAIN_MM"].sum().groupby(["CITY", "MONTH"]).mean()
    table = pd.concat([temp, rain], axis=1).reset_index()
    table.columns = ["CITY", "MONTH", "mean_temp_c", "avg_monthly_rain_mm"]
    return table.round(1)


# Function for query 2 (frequent patterns): association rules between weather conditions
# Input: cleaned DataFrame, minimal support, minimal lift
# Output: table of rules "conditions -> event" with support, confidence, lift
def query_2(df, min_support=0.03, min_lift=1.3):
    basket = pd.DataFrame(index=df.index)
    for name in EVENTS:
        basket[name] = df[name]
    basket["COLD"] = df["TEMP_C"] < 5
    basket["HOT"] = df["TEMP_C"] > 25
    basket["LOW_VISIBILITY"] = df["VISIB"] < 5
    basket["WINDY"] = df["WDSP"] > 10
    basket["LOW_PRESSURE"] = df["SLP"] < 1010
    basket = basket.fillna(False).astype(bool)
    items = apriori(basket, min_support=min_support, use_colnames=True)
    rules = association_rules(items, metric="confidence", min_threshold=0.5)
    # keep only rules that predict a disruption (fog, rain or thunder), with a real link (lift)
    rules = rules[(rules["lift"] >= min_lift) & (rules["consequents"].apply(len) == 1)]
    rules = rules[rules["consequents"].apply(lambda c: list(c)[0] in ["FOG", "RAIN", "THUNDER"])]
    rules["IF"] = rules["antecedents"].apply(lambda s: " + ".join(sorted(s)))
    rules["THEN"] = rules["consequents"].apply(lambda s: list(s)[0])
    return rules[["IF", "THEN", "support", "confidence", "lift"]].sort_values("lift", ascending=False).round(2)


# Function for query 3 (temporal): forecast of the monthly mean temperature of one city
# Input: cleaned DataFrame, city name, number of months to forecast
# Output: (observed monthly series, forecast series)
def query_3(df, city, months=24):
    series = df[df["CITY"] == city].set_index("DATE")["TEMP_C"].resample("MS").mean()
    model = ExponentialSmoothing(series, trend=None, seasonal="add", seasonal_periods=12).fit()
    return series, model.forecast(months)


# Function for query 4 (spatial): group the stations with a similar climate
# Input: cleaned DataFrame
# Output: (table with one row per station, its 7 indicators and its group,
#          table of the standardized indicators, silhouette score of the k kept)
#         same method as the notebook: 7 indicators, standardization, K-Means, k chosen with the silhouette
def query_4(df):
    df = df.assign(DEWP_C=(df["DEWP"].replace(9999.9, None).astype(float) - 32) * 5 / 9)
    table = df.groupby("CITY").agg(
        mean_temp_c=("TEMP_C", "mean"),
        mean_dewp_c=("DEWP_C", "mean"),
        mean_wind_kn=("WDSP", "mean"),
        rain_days_pct=("RAIN", "mean"),
        fog_days_pct=("FOG", "mean"),
        thunder_days_pct=("THUNDER", "mean"),
        lat=("LATITUDE", "first"),
        lon=("LONGITUDE", "first"),
    )
    for col in ["rain_days_pct", "fog_days_pct", "thunder_days_pct"]:
        table[col] = table[col] * 100
    # total rain of each year, then the mean over the years
    table["annual_rain_mm"] = df.groupby(["CITY", "YEAR"])["RAIN_MM"].sum().groupby("CITY").mean()
    indicators = ["mean_temp_c", "mean_dewp_c", "mean_wind_kn", "rain_days_pct",
                  "fog_days_pct", "thunder_days_pct", "annual_rain_mm"]
    scaled = pd.DataFrame(StandardScaler().fit_transform(table[indicators]), index=table.index, columns=indicators)
    # the silhouette needs 2 <= k <= number of stations - 1
    best_k, best_score = 2, -1
    for k in range(2, len(table)):
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(scaled)
        score = silhouette_score(scaled, labels)
        if score > best_score:
            best_k, best_score, best_labels = k, score, labels
    table["group"] = ["group " + str(g + 1) for g in best_labels]
    return table.reset_index().round(2), scaled.round(2), round(best_score, 2)


# Function for query 4: distance between the standardized profiles of every pair of stations
# Input: table of the standardized indicators (second output of query_4)
# Output: square table city x city of the Euclidean distances (0 = identical climate)
def station_distances(scaled):
    cities = scaled.index
    dist = pd.DataFrame(index=cities, columns=cities, dtype=float)
    for a in cities:
        for b in cities:
            dist.loc[a, b] = ((scaled.loc[a] - scaled.loc[b]) ** 2).sum() ** 0.5
    return dist.round(2)


# Page
st.set_page_config(page_title="GSOD dashboard", layout="wide")
st.title(TITLE)
st.write(f"**Dataset:** {DATASET}")
st.write(f"**Team:** {TEAM}")
data = load_data()
tab1, tab2, tab3, tab4 = st.tabs(["Query 1 - Climate", "Query 2 - Patterns", "Query 3 - Forecast", "Query 4 - Stations"])

with tab1:
    st.write("Mean temperature and mean monthly rain of each city.")
    t = query_1(data)
    st.plotly_chart(px.line(t, x="MONTH", y="mean_temp_c", color="CITY", markers=True, title="Mean temperature (°C)"))
    st.plotly_chart(px.bar(t, x="MONTH", y="avg_monthly_rain_mm", color="CITY", barmode="group", title="Mean rain per month (mm)"))

with tab2:
    st.write("Weather conditions that often come with fog, rain or thunder (association rules).")
    city = st.selectbox("City", CITIES, key="city2")
    rules = query_2(data[data["CITY"] == city])
    st.dataframe(rules, hide_index=True)

with tab3:
    st.write("Forecast of the monthly mean temperature (Holt-Winters).")
    city = st.selectbox("City", CITIES, key="city3")
    observed, forecast = query_3(data, city)
    fig = px.line(observed, title=f"{city}: observed and forecast of the next 24 months")
    fig.add_scatter(x=forecast.index, y=forecast.values, name="forecast", line=dict(dash="dash"))
    fig.update_layout(showlegend=False, yaxis_title="°C", xaxis_title="")
    st.plotly_chart(fig)

with tab4:
    st.write("Stations grouped by similar climate: 7 standardized indicators, K-Means, number of groups chosen with the silhouette score.")
    stations, scaled, silhouette = query_4(data)
    st.write(f"**Silhouette score:** {silhouette} (above 0.5 the groups are well separated). With only 3 stations, only k = 2 can be tested.")
    st.plotly_chart(px.scatter_geo(stations, lat="lat", lon="lon", color="group", text="CITY", scope="usa",
                                   title="Position of the stations, coloured by climate group"))
    profile = scaled.reset_index().melt(id_vars="CITY", var_name="indicator", value_name="z_score")
    st.plotly_chart(px.bar(profile, x="indicator", y="z_score", color="CITY", barmode="group",
                           title="Climate profile of each station (standardized indicators, 0 = mean of the stations)"))
    st.plotly_chart(px.imshow(station_distances(scaled), text_auto=True, color_continuous_scale="Blues",
                              title="Distance between the climate profiles (0 = identical climate)"))
    st.dataframe(stations, hide_index=True)