# ==========================================
# 📊 Streamlit Dashboard for SAHeart & COVID-19 Analysis
# ==========================================
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
from prophet import Prophet

# --------------------------------------------
# 🗂️ Load Datasets
# --------------------------------------------
@st.cache_data
def load_data():
    heart_df = pd.read_csv("SAHeart.csv")
    covid_df = pd.read_csv("covid19-za-cumulativetotals.csv")

    # Basic cleaning
    heart_df.drop_duplicates(inplace=True)
    covid_df.drop_duplicates(inplace=True)
    
    # Merge on index (for simplicity)
    merged_df = pd.concat([heart_df, covid_df.reset_index(drop=True)], axis=1)
    return heart_df, covid_df, merged_df

admission_df, mortality_df, merged_df = load_data()

st.title("📈 Health Data Dashboard: SAHeart & COVID-19 Datasets")

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.radio("Choose a page:", ["📊 Overview", "🩺 SAHeart Analysis", "🦠 COVID-19 Analysis", "🔮 Forecasting"])

# ==========================================
# 📊 OVERVIEW
# ==========================================
if page == "📊 Overview":
    st.header("Dataset Overview")
    st.write("### SAHeart Dataset Preview")
    st.dataframe(admission_df.head())

    st.write("### COVID-19 Dataset Preview")
    st.dataframe(mortality_df.head())

    st.write("### Merged Dataset Preview")
    st.dataframe(merged_df.head())

    st.write("**Dataset Shapes:**")
    st.write(f"SAHeart: {admission_df.shape}, COVID-19: {mortality_df.shape}, Merged: {merged_df.shape}")

# ==========================================
# 🩺 SAHEART ANALYSIS
# ==========================================
elif page == "🩺 SAHeart Analysis":
    st.header("SAHeart Data Exploration")

    numeric_cols = admission_df.select_dtypes(include=np.number).columns.tolist()
    selected_x = st.selectbox("Select X-axis variable:", numeric_cols)
    selected_y = st.selectbox("Select Y-axis variable:", numeric_cols)

    fig, ax = plt.subplots(figsize=(6,4))
    sns.scatterplot(data=admission_df, x=selected_x, y=selected_y, ax=ax)
    st.pyplot(fig)

    # Modeling
    if st.button("Train Models on SAHeart"):
        df = admission_df.copy()
        if 'chd' in df.columns:
            X = df.drop('chd', axis=1)._get_numeric_data()
            y = df['chd']
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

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

# ==========================================
# 🦠 COVID-19 ANALYSIS
# ==========================================
elif page == "🦠 COVID-19 Analysis":
    st.header("COVID-19 Data Analysis")

    if 'date' in mortality_df.columns:
        mortality_df['date'] = pd.to_datetime(mortality_df['date'], errors='coerce')

    numeric_cols = mortality_df.select_dtypes(include=np.number).columns.tolist()
    selected_metric = st.selectbox("Select variable to visualize:", numeric_cols)

    fig, ax = plt.subplots(figsize=(8,4))
    plt.plot(mortality_df['date'], mortality_df[selected_metric])
    plt.title(f"{selected_metric} Over Time")
    st.pyplot(fig)

    # Simple Regression Example
    if st.button("Train Models on COVID-19"):
        df = mortality_df.dropna(subset=[selected_metric]).copy()
        df = df.select_dtypes(include=[np.number])
        X = df.drop(selected_metric, axis=1)
        y = df[selected_metric]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        dt = DecisionTreeRegressor(random_state=42)
        rf = RandomForestRegressor(random_state=42, n_estimators=100)
        dt.fit(X_train, y_train)
        rf.fit(X_train, y_train)

        y_pred_dt = dt.predict(X_test)
        y_pred_rf = rf.predict(X_test)

        st.write("### 🌳 Decision Tree Performance:")
        st.write("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_dt)))
        st.write("R²:", r2_score(y_test, y_pred_dt))

        st.write("### 🌲 Random Forest Performance:")
        st.write("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_rf)))
        st.write("R²:", r2_score(y_test, y_pred_rf))

# ==========================================
# 🔮 FORECASTING WITH PROPHET
# ==========================================
elif page == "🔮 Forecasting":
    st.header("COVID-19 Case Forecasting with Prophet")

    if 'date' in mortality_df.columns and 'total' in mortality_df.columns:
        forecast_df = mortality_df[['date', 'total']].rename(columns={'date':'ds', 'total':'y'})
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
        st.error("COVID-19 dataset must include 'date' and 'total' columns.")
