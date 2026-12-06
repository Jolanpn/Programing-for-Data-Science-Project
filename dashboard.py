# Dashboard of the project (Programming for Data Science - ESILV)
# Run it from the root of the repository:   streamlit run dashboard.py
#
# The functions below are copied from main.ipynb, so the dashboard shows exactly the same
# results as the notebook. If a function changes in the notebook, copy it here too.

import os
import glob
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


# =====================================================================================
# Step 1 and 2: loading and cleaning
# =====================================================================================

# Missing-value codes used by GSOD, per variable (a value equal to its code means "not measured")
MISSING_CODES = {
    "TEMP": 9999.9, "DEWP": 9999.9, "SLP": 9999.9, "STP": 999.9,   # STP uses 999.9 in these files
    "VISIB": 999.9, "WDSP": 999.9, "MXSPD": 999.9, "GUST": 999.9,
    "MAX": 9999.9, "MIN": 9999.9, "PRCP": 99.99, "SNDP": 999.9,
}


# Function to load the dataset
# Input: folder containing one csv file per city (file name = city name, e.g. miami.csv)
# Output: one DataFrame with all the cities; a CITY column is added from the file name,
#         and DATE is converted to a real date type
def load_data(folder="data"):
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))   # all the city files
    frames = []
    for f in files:
        city = os.path.splitext(os.path.basename(f))[0]         # "miami.csv" -> "miami"
        part = pd.read_csv(f, parse_dates=["DATE"])              # DATE read as a date, not as text
        part.insert(0, "CITY", city)                             # remember which city the rows come from
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


# Function to clean the data (preprocessing)
# Input: raw DataFrame (output of load_data) and the dictionary of missing-value codes
# Output: cleaned DataFrame (see the markdown above for every decision)
def clean_data(df, codes=MISSING_CODES):
    out = df.copy()

    # 1. missing-value codes -> NaN (so that they are ignored by means, sums, etc.)
    for col, code_value in codes.items():
        out[col] = out[col].where(out[col] != code_value)

    # 2. drop the columns we decided not to use (reasons in the markdown above)
    attributes = [c for c in out.columns if c.endswith("_ATTRIBUTES")]
    out = out.drop(columns=["SNDP", "STP", "GUST"] + attributes)

    # 3. convert US units to metric units (Fahrenheit -> Celsius, inches -> millimetres)
    for col in ["TEMP", "DEWP", "MAX", "MIN"]:
        out[col + "_C"] = ((out[col] - 32) * 5 / 9).round(2)
    out["PRCP_MM"] = (out["PRCP"] * 25.4).round(2)
    out = out.drop(columns=["TEMP", "DEWP", "MAX", "MIN", "PRCP"])

    # 4. FRSHTT: restore the 6 characters and split them into 6 True/False columns
    events = out["FRSHTT"].astype(str).str.zfill(6)
    for i, name in enumerate(["FOG", "RAIN", "SNOW", "HAIL", "THUNDER", "TORNADO"]):
        out[name] = events.str[i] == "1"
    out = out.drop(columns=["FRSHTT"])

    # 5. calendar columns used by the queries
    out["YEAR"] = out["DATE"].dt.year
    out["MONTH"] = out["DATE"].dt.month
    return out

# =====================================================================================
# Query 1: climate of each city month by month
# =====================================================================================

# Function to compute the climate of each city for each month (Query 1)
# Input: cleaned DataFrame (output of clean_data)
# Output: DataFrame with one row per city and month, and the 3 indicators
def query_monthly_climate(df):
    # temperature indicators: one value per city and month
    table = df.groupby(["CITY", "MONTH"]).agg(
        mean_temp_c=("TEMP_C", "mean"),
        record_high_c=("MAX_C", "max"),
    )

    # rain: total of each month of each year, then the mean over the years
    rain_per_month = df.groupby(["CITY", "YEAR", "MONTH"])["PRCP_MM"].sum()
    table["avg_monthly_rain_mm"] = rain_per_month.groupby(["CITY", "MONTH"]).mean()

    return table.round(1).reset_index()


# Names of the months, used on the x axis of the 3 graphs of query 1
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# Function to give each city one fixed colour, so that a city has the same colour in the 3 graphs (Query 1)
# Input: DataFrame returned by query_monthly_climate
# Output: dictionary {city: colour}
def city_colors(table):
    palette = px.colors.qualitative.Plotly
    cities = sorted(table["CITY"].unique())
    return {city: palette[i % len(palette)] for i, city in enumerate(cities)}


# Function to apply the common layout of the 3 graphs of query 1 (month names, axis titles, style)
# Input: Plotly figure, title of the graph, title of the y axis (with its unit)
# Output: the same figure, formatted
def format_month_figure(fig, title, y_title):
    fig.update_xaxes(title_text="Month", tickmode="array", tickvals=list(range(1, 13)), ticktext=MONTH_NAMES)
    fig.update_yaxes(title_text=y_title)
    fig.update_layout(title=title, template="plotly_white", legend_title_text="City", height=420)
    # readable city names in the legend: "los_angeles" -> "Los Angeles"
    fig.for_each_trace(lambda trace: trace.update(name=trace.name.replace("_", " ").title()))
    return fig


# Function to draw the mean temperature of each month (Query 1, Graph 1)
# Input: DataFrame returned by query_monthly_climate
# Output: Plotly figure, one line per city
def plot_monthly_temperature(table):
    fig = px.line(table, x="MONTH", y="mean_temp_c", color="CITY", markers=True,
                  color_discrete_map=city_colors(table),
                  labels={"MONTH": "Month", "mean_temp_c": "Mean temperature (°C)"})
    return format_month_figure(fig, "Graph 1: mean temperature of each month (2000-2024)", "Mean temperature (°C)")


# Function to draw the average rain of each month (Query 1, Graph 2)
# Input: DataFrame returned by query_monthly_climate
# Output: Plotly figure, grouped bars (one bar per city for each month)
def plot_monthly_rain(table):
    fig = px.bar(table, x="MONTH", y="avg_monthly_rain_mm", color="CITY", barmode="group",
                 color_discrete_map=city_colors(table),
                 labels={"MONTH": "Month", "avg_monthly_rain_mm": "Average rain (mm)"})
    return format_month_figure(fig, "Graph 2: average rain of each month (2000-2024)", "Average rain per month (mm)")


# Function to draw the record of heat of each month (Query 1, Graph 3)
# Input: DataFrame returned by query_monthly_climate
# Output: Plotly figure, one line with points per city
def plot_monthly_record_high(table):
    fig = px.line(table, x="MONTH", y="record_high_c", color="CITY", markers=True,
                  color_discrete_map=city_colors(table),
                  labels={"MONTH": "Month", "record_high_c": "Record high (°C)"})
    return format_month_figure(fig, "Graph 3: record of heat of each month (2000-2024)", "Record high temperature (°C)")


# Function to display the 3 graphs of query 1
# Input: DataFrame returned by query_monthly_climate
# Output: none (the 3 figures are displayed one after the other)
def show_monthly_climate(table):
    plot_monthly_temperature(table).show()
    plot_monthly_rain(table).show()
    plot_monthly_record_high(table).show()

# =====================================================================================
# Query 2: frequent patterns (association rules)
# =====================================================================================

# Items of query 2
TARGETS = ["FOG", "RAIN", "THUNDER"] # consequents we are interested in
EVENTS = ["FOG", "RAIN", "THUNDER", "SNOW"] # FRSHTT flags used as items


# Function to build the transactions (one basket per day and per city)
# Input: cleaned DataFrame, columns used to compute the quartiles
#        (("CITY") = quartiles of the city, ("CITY", "MONTH") = quartiles of the city for that month,
#         () = global quartiles across all rows),
#        with_city: add one item CITY=<name> (old pooled method)
# Output: boolean DataFrame, one row per day and city, one column per item (the shape apriori expects)
def make_baskets(df, by=("CITY",)):
    def high(col):
        return df[col] >= df.groupby(list(by))[col].transform(lambda s: s.quantile(0.75))
    def low(col):
        return df[col] <= df.groupby(list(by))[col].transform(lambda s: s.quantile(0.25))
    basket = df[EVENTS].copy()
    basket["WARM"], basket["COLD"] = high("TEMP_C"), low("TEMP_C")
    basket["HUMID"] = high("DEWP_C")
    basket["WINDY"] = high("WDSP")
    basket["LOW_VISIBILITY"] = low("VISIB")
    basket["HIGH_PRESSURE"], basket["LOW_PRESSURE"] = high("SLP"), low("SLP")
    return basket.astype(bool)


# Function to label each rule: normal, redundant or kept
# Input: rules DataFrame (with antecedents, consequents, confidence), minimum gain of confidence
# Output: same DataFrame with a TYPE column
#   normal  : THUNDER -> RAIN (a thunderstorm comes with rain) or LOW_VISIBILITY -> FOG (fog = low visibility)
#   redundant: a rule with a smaller antecedent and the same consequent has a confidence at most min_gain lower
#   kept     : the others
def label_rules(rules, min_gain=0.05):
    types = []
    for _, r in rules.iterrows():
        a, b = r["antecedents"], next(iter(r["consequents"]))
        general = rules[(rules["consequents"] == r["consequents"]) & rules["antecedents"].apply(lambda x: x < a)]
        if (b == "RAIN" and "THUNDER" in a) or (b == "FOG" and "LOW_VISIBILITY" in a):
            types.append("normal")
        elif (general["confidence"] >= r["confidence"] - min_gain).any():
            types.append("redundant")
        else:
            types.append("kept")
    return rules.assign(TYPE=types)


# Function to extract the frequent itemsets and the association rules A -> target
# Input: basket (output of make_baskets), minimum support, confidence and lift, list of target items
# Output: DataFrame of the rules (RULE, support, confidence, lift, TYPE), sorted by lift
def mine_rules(basket, min_support=0.03, min_conf=0.5, min_lift=1.3, targets=TARGETS):
    itemsets = apriori(basket, min_support=min_support, use_colnames=True)
    if itemsets.empty:
        return pd.DataFrame(columns=["RULE", "antecedents", "consequents", "support", "confidence", "lift", "TYPE"])
    try:
        rules = association_rules(itemsets, num_itemsets=len(basket), metric="confidence", min_threshold=min_conf)
    except TypeError:
        rules = association_rules(itemsets, metric="confidence", min_threshold=min_conf)
    if rules.empty:
        return pd.DataFrame(columns=["RULE", "antecedents", "consequents", "support", "confidence", "lift", "TYPE"])
    one_target = rules["consequents"].apply(lambda c: len(c) == 1 and next(iter(c)) in targets)
    rules = rules[one_target & (rules["lift"] >= min_lift)].copy()
    if rules.empty:
        return pd.DataFrame(columns=["RULE", "antecedents", "consequents", "support", "confidence", "lift", "TYPE"])
    rules["RULE"] = (rules["antecedents"].apply(lambda a: " + ".join(sorted(a))) + " -> "
                     + rules["consequents"].apply(lambda c: next(iter(c))))
    rules = label_rules(rules)
    cols = ["RULE", "antecedents", "consequents", "support", "confidence", "lift", "TYPE"]
    return rules[cols].sort_values("lift", ascending=False).round(3).reset_index(drop=True)


# Function to run Apriori separately for each city
# Input: cleaned DataFrame, columns used for the quartiles (see make_baskets), thresholds of mine_rules
# Output: DataFrame of the rules of every city, with a CITY column
def rules_per_city(df, by=("CITY",), **thresholds):
    parts = []
    for city, days in df.groupby("CITY"):
        rules = mine_rules(make_baskets(days, by=by), **thresholds)
        parts.append(rules.assign(CITY=city))
    return pd.concat(parts, ignore_index=True)


# Function to measure the effect of the minimal support (TP9, exercise 1), for each city
# Input: cleaned DataFrame, list of minimal supports
# Output: DataFrame (CITY, min_support, itemsets, rules) with the number of frequent itemsets
#         and of rules A -> target (confidence >= 50 %, lift >= 1.3) for each sigma
def support_curve(df, supports):
    rows = []
    for city, days in df.groupby("CITY"):
        basket = make_baskets(days)
        for s in supports:
            n_itemsets = len(apriori(basket, min_support=s))
            n_rules = len(mine_rules(basket, min_support=s))
            rows.append({"CITY": city, "min_support": s, "itemsets": n_itemsets, "rules": n_rules})
    return pd.DataFrame(rows)


# Function to plot the number of itemsets and rules against the minimal support
# Input: output of support_curve
# Output: plotly figure (one panel per measure, one line per city)
def plot_support_curve(curve):
    long = curve.melt(id_vars=["CITY", "min_support"], value_vars=["itemsets", "rules"],
                      var_name="count of", value_name="number")
    fig = px.line(long, x="min_support", y="number", color="CITY", facet_col="count of", markers=True,
                  title="Number of frequent itemsets and rules against the minimal support")
    fig.update_yaxes(matches=None, showticklabels=True)
    fig.add_vline(x=0.03, line_dash="dash", line_color="grey")    # threshold used in the query
    return fig


# Function to plot how often each event happens in each month (time cycles, one panel per city)
# Input: cleaned DataFrame
# Output: plotly figure: % of the days with FOG, RAIN, THUNDER per month
def plot_event_months(df):
    share = (df.groupby(["CITY", "MONTH"])[TARGETS].mean() * 100).reset_index()
    long = share.melt(id_vars=["CITY", "MONTH"], var_name="EVENT", value_name="% of days")
    fig = px.line(long, x="MONTH", y="% of days", color="EVENT", facet_col="CITY", markers=True,
                  title="Share of the days with each event, per month")
    fig.update_xaxes(dtick=1)
    return fig

# =====================================================================================
# Query 3: forecast of the monthly temperature
# =====================================================================================

# Function to forecast with Holt-Winters (level + yearly cycle, no trend) (Query 3)
# Input: monthly temperature series, number of months to forecast
# Output: numpy array of the forecast temperatures
def holt_winters_forecast(series, months):
    model = ExponentialSmoothing(series, trend=None, seasonal="add", seasonal_periods=12,
                                 initialization_method="estimated").fit(optimized=True)
    return model.forecast(months).to_numpy()


# Function to forecast by repeating the last observed year (seasonal naive) (Query 3)
# Input: monthly temperature series, number of months to forecast
# Output: numpy array of the forecast temperatures
def seasonal_naive_forecast(series, months):
    last_year = series.iloc[-12:].to_numpy()
    return np.tile(last_year, int(np.ceil(months / 12)))[:months]


# Function to forecast with the average of each calendar month (climatology) (Query 3)
# Input: monthly temperature series, dates (first day of each month) to forecast
# Output: numpy array of the forecast temperatures
def monthly_average_forecast(series, dates):
    month_means = series.groupby(series.index.month).mean()
    return month_means.reindex(dates.month).to_numpy()


# Function to compare the 3 models on the last months, then forecast the future with the best one (Query 3)
# Input: cleaned DataFrame, number of test months, number of months to forecast
# Output: (DataFrame of the errors MAE / RMSE of each model for each city,
#          DataFrame of the forecast of each city with the model used)
def forecast_monthly_temperature(clean_df, test_months=24, forecast_months=24):
    metric_rows, forecast_frames = [], []
    for city, city_data in clean_df.groupby("CITY"):
        # monthly mean temperature: 300 months (2000-2024) per city
        monthly = city_data.set_index("DATE")["TEMP_C"].resample("MS").mean()
        if monthly.isna().any():  # a missing month would shift the yearly cycle
            raise ValueError(f"{city}: at least one month has no temperature")

        # validation: the last test_months are hidden from the models
        train, test = monthly.iloc[:-test_months], monthly.iloc[-test_months:]
        predictions = {
            "Holt-Winters": holt_winters_forecast(train, test_months),
            "Seasonal naive": seasonal_naive_forecast(train, test_months),
            "Monthly average": monthly_average_forecast(train, test.index),
        }
        city_metrics = []
        for model_name, predicted in predictions.items():
            errors = test.to_numpy() - predicted
            city_metrics.append({"CITY": city, "MODEL": model_name,
                                 "MAE_C": np.mean(np.abs(errors)),
                                 "RMSE_C": np.sqrt(np.mean(errors ** 2))})

        # best model = lowest MAE (RMSE breaks a tie)
        best_model = min(city_metrics, key=lambda row: (row["MAE_C"], row["RMSE_C"]))["MODEL"]
        for row in city_metrics:
            row["SELECTED_FOR_FORECAST"] = row["MODEL"] == best_model
        metric_rows.extend(city_metrics)

        # forecast: the best model is refitted on the whole series (2000-2024)
        future_dates = pd.date_range(monthly.index[-1] + pd.offsets.MonthBegin(1),
                                     periods=forecast_months, freq="MS")
        if best_model == "Holt-Winters":
            future_values = holt_winters_forecast(monthly, forecast_months)
        elif best_model == "Seasonal naive":
            future_values = seasonal_naive_forecast(monthly, forecast_months)
        else:
            future_values = monthly_average_forecast(monthly, future_dates)
        forecast_frames.append(pd.DataFrame({"CITY": city, "DATE": future_dates,
                                             "FORECAST_TEMP_C": future_values, "MODEL": best_model}))

    metrics = pd.DataFrame(metric_rows).sort_values(["CITY", "MODEL"]).reset_index(drop=True)
    forecasts = pd.concat(forecast_frames, ignore_index=True)
    return metrics, forecasts


# Function to draw the observed and forecast monthly temperatures (Query 3)
# Input: cleaned DataFrame, forecast table (output of forecast_monthly_temperature),
#        first month shown (the models use the whole history, the graph zooms on the end)
# Output: Plotly figure, one panel per city: observed (solid line) and forecast (dashed line),
#         same colour per city as in query 1, grey zone = forecast period
def plot_monthly_temperature_forecasts(clean_df, forecasts, start="2020-01-01"):
    cities = sorted(forecasts["CITY"].unique())
    colors = city_colors(forecasts)
    models = forecasts.groupby("CITY")["MODEL"].first()
    titles = [f"{city.replace('_', ' ').title()} (forecast: {models[city]})" for city in cities]
    fig = make_subplots(rows=len(cities), cols=1, shared_xaxes=True, subplot_titles=titles,
                        vertical_spacing=0.08)

    for row, city in enumerate(cities, start=1):
        history = clean_df[clean_df["CITY"] == city].set_index("DATE")["TEMP_C"].resample("MS").mean()
        history = history[history.index >= start]
        city_forecast = forecasts[forecasts["CITY"] == city]
        # the forecast line starts at the last observed month so that the two lines are joined
        forecast_x = [history.index[-1]] + list(city_forecast["DATE"])
        forecast_y = [history.iloc[-1]] + list(city_forecast["FORECAST_TEMP_C"])
        fig.add_trace(go.Scatter(x=history.index, y=history.values, mode="lines+markers",
                                 line=dict(color=colors[city]), marker=dict(size=4),
                                 name="observed", hovertemplate="%{x|%b %Y}: %{y:.1f} °C"), row=row, col=1)
        fig.add_trace(go.Scatter(x=forecast_x, y=forecast_y, mode="lines+markers",
                                 line=dict(color=colors[city], dash="dash"), marker=dict(size=4),
                                 name="forecast", hovertemplate="%{x|%b %Y}: %{y:.1f} °C"), row=row, col=1)
        fig.update_yaxes(title_text="°C", row=row, col=1)

    # grey zone and vertical line: where the forecast starts
    first, last = forecasts["DATE"].min(), forecasts["DATE"].max()
    fig.add_vrect(x0=first, x1=last, fillcolor="lightgrey", opacity=0.25, line_width=0, row="all", col=1)
    fig.add_vline(x=first, line_dash="dot", line_color="grey", row="all", col=1)
    fig.update_xaxes(dtick="M12", tickformat="%Y")
    months = len(forecasts) // len(cities)
    title = (f"Monthly mean temperature: observed {pd.Timestamp(start).year}-{(first - pd.offsets.MonthBegin(1)).year} "
             f"(solid) and {months}-month forecast (dashed, grey zone)")
    fig.update_layout(title=title,
                      template="plotly_white", height=300 * len(cities), showlegend=False)
    return fig

# =====================================================================================
# Query 4: stations with a similar climate
# =====================================================================================

# The 7 climate indicators used by query 4 (name of the column -> meaning)
CLIMATE_INDICATORS = {
    "mean_temp_c": "mean temperature (C)",
    "mean_dewp_c": "mean dew point (C)",
    "mean_wind_kn": "mean wind speed (knots)",
    "rain_days_pct": "share of rain days (%)",
    "fog_days_pct": "share of fog days (%)",
    "thunder_days_pct": "share of thunder days (%)",
    "annual_rain_mm": "annual precipitation (mm)",
}


# Function to compute the climate profile of each station (query 4)
# Input: cleaned DataFrame (output of clean_data)
# Output: DataFrame with one row per city: name, position, and the 7 climate indicators
def station_indicators(df):
    profile = df.groupby("CITY").agg(
        name=("NAME", "first"), latitude=("LATITUDE", "first"), longitude=("LONGITUDE", "first"),
        mean_temp_c=("TEMP_C", "mean"), mean_dewp_c=("DEWP_C", "mean"), mean_wind_kn=("WDSP", "mean"),
        rain_days_pct=("RAIN", "mean"), fog_days_pct=("FOG", "mean"), thunder_days_pct=("THUNDER", "mean"))
    for col in ["rain_days_pct", "fog_days_pct", "thunder_days_pct"]:
        profile[col] = profile[col] * 100                         # share of days (0-1) -> percentage
    yearly_rain = df.groupby(["CITY", "YEAR"])["PRCP_MM"].sum()  # total rain of each year (NaN days ignored)
    profile["annual_rain_mm"] = yearly_rain.groupby("CITY").mean()  # mean over the 25 years
    return profile.round(2)


# Function to group the stations with similar climates (query 4)
# Input: output of station_indicators, largest number of groups to try (k_max)
# Output: (profile with a CLUSTER column, DataFrame of the silhouette score of each k tested)
#         the indicators are standardized (mean 0, std 1) so that the mm do not dominate the degrees,
#         then K-Means is run for every k from 2 to k_max and the k with the best silhouette is kept
def cluster_stations(profile, k_max=6):
    n = len(profile)
    if n < 3:
        raise ValueError("At least 3 stations are needed (the silhouette needs 2 <= k <= n - 1).")
    X = StandardScaler().fit_transform(profile[list(CLIMATE_INDICATORS)])
    scores, labels = [], {}
    for k in range(2, min(k_max, n - 1) + 1):                    # silhouette is only defined for k <= n - 1
        model = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
        labels[k] = model.labels_
        scores.append({"k": k, "silhouette": round(silhouette_score(X, model.labels_), 3)})
    scores = pd.DataFrame(scores)
    best_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
    out = profile.copy()
    out["CLUSTER"] = ["group " + str(c + 1) for c in labels[best_k]]
    return out, scores


# Function to draw the stations on a map of the USA, coloured by climate group (query 4)
# Input: output of cluster_stations (profile with the CLUSTER column)
# Output: plotly figure (one point per station, the indicators are shown when hovering)
def plot_climate_map(clustered):
    data = clustered.reset_index()
    fig = px.scatter_geo(
        data, lat="latitude", lon="longitude", color="CLUSTER", text="CITY",
        hover_name="name", hover_data={c: True for c in CLIMATE_INDICATORS} | {"latitude": False, "longitude": False},
        scope="usa", title="Graph 3: position of the stations, coloured by climate group (K-Means)")
    fig.update_traces(marker=dict(size=14), textposition="top center")
    return fig


# Function to compare the climate groups (query 4)
# Input: output of cluster_stations
# Output: DataFrame with the mean of each indicator per group and the stations of each group
def describe_clusters(clustered):
    means = clustered.groupby("CLUSTER")[list(CLIMATE_INDICATORS)].mean().round(2)
    means["stations"] = clustered.reset_index().groupby("CLUSTER")["CITY"].apply(", ".join)
    return means



# Short names of the 7 indicators, used on the axes of the graphs of query 4
INDICATOR_LABELS = {
    "mean_temp_c": "Temperature", "mean_dewp_c": "Dew point", "mean_wind_kn": "Wind",
    "rain_days_pct": "Rain days", "fog_days_pct": "Fog days", "thunder_days_pct": "Thunder days",
    "annual_rain_mm": "Annual rain",
}


# Function to standardize the 7 indicators of each station (query 4)
# Input: output of station_indicators
# Output: DataFrame (one row per city, one column per indicator) of the z-scores:
#         0 = mean of the stations, +1 = one standard deviation above, -1 = one below.
#         These are exactly the values K-Means works on.
def standardized_indicators(profile):
    X = StandardScaler().fit_transform(profile[list(CLIMATE_INDICATORS)])
    return pd.DataFrame(X, index=profile.index, columns=list(CLIMATE_INDICATORS)).round(2)


# Function to draw the climate profile of each station (query 4, Graph 1)
# Input: output of station_indicators
# Output: Plotly figure, grouped bars: for each indicator, one bar per city (z-score)
def plot_climate_profile(profile):
    z = standardized_indicators(profile).rename(columns=INDICATOR_LABELS).reset_index()
    long = z.melt(id_vars="CITY", var_name="indicator", value_name="z_score")
    fig = px.bar(long, x="indicator", y="z_score", color="CITY", barmode="group",
                 color_discrete_map=city_colors(long),
                 labels={"indicator": "Indicator", "z_score": "Standardized value (z-score)"})
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.update_layout(title="Graph 1: climate profile of each station (standardized indicators, 2000-2024)",
                      template="plotly_white", legend_title_text="City", height=450)
    fig.for_each_trace(lambda trace: trace.update(name=trace.name.replace("_", " ").title()))
    return fig


# Function to compute the distance between every pair of stations (query 4)
# Input: output of station_indicators
# Output: square DataFrame (city x city) of the Euclidean distances between the standardized
#         profiles; this is the distance K-Means uses to build the groups
def station_distances(profile):
    z = standardized_indicators(profile)
    diff = z.values[:, None, :] - z.values[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    names = [c.replace("_", " ").title() for c in z.index]
    return pd.DataFrame(dist, index=names, columns=names).round(2)


# Function to draw the distances between the stations as a heatmap (query 4, Graph 2)
# Input: output of station_indicators
# Output: Plotly figure, one cell per pair of stations, the value is written in the cell
def plot_station_distances(profile):
    dist = station_distances(profile)
    fig = px.imshow(dist, text_auto=True, color_continuous_scale="Blues",
                    labels={"x": "Station", "y": "Station", "color": "Distance"})
    fig.update_layout(title="Graph 2: distance between the climate profiles (0 = identical climate)",
                      template="plotly_white", height=450, width=600)
    return fig

# =====================================================================================
# Streamlit page
# =====================================================================================

TITLE = "Weather of US airports: climate, patterns, forecast and stations"
DATASET = ("NOAA Global Summary of the Day (GSOD): daily weather of 3 US airport stations "
           "(Chicago, Los Angeles, Miami), 2000-2024")
TEAM = "NALLET--PANG Jolan, THEBAUD-PERRIER Tony, DOSSA Cécilia Sessi, KADJI DIFFO Einstein"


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


# Function to get the number of itemsets and rules for several minimal supports, kept in memory (query 2)
# Input: none
# Output: DataFrame (output of support_curve)
@st.cache_data
def get_support_curve():
    return support_curve(get_clean_data(), [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2])


# Function to get the validation errors and the forecasts, kept in memory (query 3)
# Input: none
# Output: (metrics DataFrame, forecasts DataFrame) (output of forecast_monthly_temperature)
@st.cache_data
def get_forecasts():
    return forecast_monthly_temperature(get_clean_data())


# Function to get the climate profiles and the groups, kept in memory (query 4)
# Input: none
# Output: (profile, profile with the CLUSTER column, silhouette score of each k)
@st.cache_data
def get_clusters():
    profile = station_indicators(get_clean_data())
    clustered, scores = cluster_stations(profile)
    return profile, clustered, scores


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
tab1, tab2, tab3, tab4 = st.tabs(["Query 1 - Climate", "Query 2 - Patterns",
                                  "Query 3 - Forecast", "Query 4 - Stations"])

with tab1:
    st.subheader("How do the temperature and the rain change during the year in each city?")
    st.markdown("Daily rows grouped by city and month, over 2000-2024. The rain of a month is the total of "
                "the month, averaged over the 25 years.")
    monthly_climate = query_monthly_climate(clean)
    st.plotly_chart(plot_monthly_temperature(monthly_climate))
    st.plotly_chart(plot_monthly_rain(monthly_climate))
    st.plotly_chart(plot_monthly_record_high(monthly_climate))
    with st.expander("Table of the 3 indicators"):
        st.dataframe(monthly_climate, hide_index=True)

with tab2:
    st.subheader("Which conditions often appear together on the same day?")
    st.markdown("One basket per day; rules *conditions -> FOG, RAIN or THUNDER* with confidence >= 50 % and "
                "lift >= 1.3, mined separately in each city. Lift = how many times more likely the event is "
                "when the conditions are true.")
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
    st.plotly_chart(plot_support_curve(get_support_curve()))

with tab3:
    st.subheader("Can we forecast the monthly mean temperature over the next 24 months?")
    st.markdown("Three models are trained on 2000-2022 and tested on 2023-2024; the one with the lowest MAE "
                "is refitted on 2000-2024 and forecasts 2025-2026.")
    metrics, forecasts = get_forecasts()
    st.dataframe(metrics.round({"MAE_C": 2, "RMSE_C": 2}), hide_index=True)
    first_year = st.slider("First year shown on the graph", 2000, 2024, 2020)
    st.plotly_chart(plot_monthly_temperature_forecasts(clean, forecasts, start=f"{first_year}-01-01"))

with tab4:
    st.subheader("Which stations have the same climate, and where are they?")
    st.markdown("7 standardized climate indicators, K-Means, number of groups chosen with the silhouette score.")
    profile, clustered, scores = get_clusters()
    best = scores["silhouette"].max()
    st.metric("Silhouette score of the groups kept", f"{best:.2f}",
              help="Above 0.5 the groups are well separated; close to 0 they are not meaningful.")
    if len(profile) <= 3:
        st.warning("With only 3 stations, only k = 2 can be tested: the groups are only an example.")
    st.plotly_chart(plot_climate_profile(profile))
    st.plotly_chart(plot_station_distances(profile))
    st.plotly_chart(plot_climate_map(clustered))
    st.dataframe(describe_clusters(clustered))
