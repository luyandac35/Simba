# ==========================================
# 📊 Streamlit Dashboard (Merged SAHeart + COVID-19)
# ==========================================
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
from prophet import Prophet

# --------------------------------------------
# 🗂️ Load Merged Dataset
# --------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("merged_dataset.csv")  # 👈 ONLY ONE FILE NEEDED
    df.drop_duplicates(inplace=True)
    return df

merged_df = load_data()

st.title("📈 Health Data Dashboard (Merged SAHeart & COVID-19)")

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.radio("Choose a page:", ["📊 Overview", "🩺 SAHeart Section", "🦠 COVID-19 Section", "🔮 Forecasting"])

# ==========================================
# 📊 OVERVIEW
# ==========================================
if page == "📊 Overview":
    st.header("Dataset Overview")
    st.write("### Preview of the Merged Dataset")
    st.dataframe(merged_df.head())
    st.write(f"**Shape:** {merged_df.shape}")
    st.write("**Columns:**", list(merged_df.columns))

    st.write("### Basic Statistics")
    st.dataframe(merged_df.describe())

# ==========================================
# 🩺 SAHEART SECTION
# ==========================================
elif page == "🩺 SAHeart Section":
    st.header("SAHeart Data Analysis")

    if 'chd' in merged_df.columns:
        heart_df = merged_df.select_dtypes(include=np.number).copy()
        heart_df = heart_df.dropna(subset=['chd'])
        
        X = heart_df.drop('chd', axis=1)
        y = heart_df['chd']
        X_scaled = StandardScaler().fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

        if st.button("Train Models (SAHeart)"):
            dt = DecisionTreeClassifier(random_state=42)
            rf = RandomForestClassifier(random_state=42, n_estimators=100)

            dt.fit(X_train, y_train)
            rf.fit(X_train, y_train)

            y_pred_dt = dt.predict(X_test)
            y_pred_rf = rf.predict(X_test)

            st.write("### 🌳 Decision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))
            st.text(classification_report(y_test, y_pred_dt))

            st.write("### 🌲 Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
            st.text(classification_report(y_test, y_pred_rf))
    else:
        st.warning("No 'chd' column found in dataset. Please ensure your merged dataset includes SAHeart columns.")

# ==========================================
# 🦠 COVID-19 SECTION
# ==========================================
elif page == "🦠 COVID-19 Section":
    st.header("COVID-19 Data Analysis")

    if 'date' in merged_df.columns:
        merged_df['date'] = pd.to_datetime(merged_df['date'], errors='coerce')
    else:
        st.warning("No 'date' column found — skipping time plots.")

    covid_numeric = merged_df.select_dtypes(include=np.number)
    if len(covid_numeric.columns) == 0:
        st.warning("No numeric COVID-19 columns found.")
    else:
        selected_metric = st.selectbox("Select variable to visualize:", covid_numeric.columns)

        if 'date' in merged_df.columns:
            fig, ax = plt.subplots(figsize=(8,4))
            plt.plot(merged_df['date'], merged_df[selected_metric])
            plt.title(f"{selected_metric} Over Time")
            st.pyplot(fig)

        if st.button("Train Models (COVID-19)"):
            df = covid_numeric.dropna(subset=[selected_metric])
            X = df.drop(selected_metric, axis=1)
            y = df[selected_metric]

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            dt = DecisionTreeRegressor(random_state=42)
            rf = RandomForestRegressor(random_state=42, n_estimators=100)
            dt.fit(X_train, y_train)
            rf.fit(X_train, y_train)

            y_pred_dt = dt.predict(X_test)
            y_pred_rf = rf.predict(X_test)

            st.write("### 🌳 Decision Tree:")
            st.write("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_dt)))
            st.write("R²:", r2_score(y_test, y_pred_dt))

            st.write("### 🌲 Random Forest:")
            st.write("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_rf)))
            st.write("R²:", r2_score(y_test, y_pred_rf))

# ==========================================
# 🔮 FORECASTING SECTION
# ==========================================
elif page == "🔮 Forecasting":
    st.header("COVID-19 Forecasting with Prophet")

    if 'date' in merged_df.columns and 'total' in merged_df.columns:
        forecast_df = merged_df[['date', 'total']].rename(columns={'date':'ds', 'total':'y'})
        forecast_df['ds'] = pd.to_datetime(forecast_df['ds'])

        model = Prophet()
        model.fit(forecast_df)

        future = model.make_future_dataframe(periods=30)
        forecast = model.predict(future)

        st.write("### Forecast Preview")
        st.dataframe(forecast.tail())

        fig1 = model.plot(forecast)
        st.pyplot(fig1)
        fig2 = model.plot_components(forecast)
        st.pyplot(fig2)
    else:
        st.error("The merged dataset must include 'date' and 'total' columns for forecasting.")
