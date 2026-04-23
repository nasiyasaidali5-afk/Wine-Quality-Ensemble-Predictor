import streamlit as st
import pandas as pd
import joblib
from sklearn.datasets import load_wine

wine_data = load_wine()

target_names = list(wine_data.target_names)

st.set_page_config(page_title='Wine Quality Ensemble Predictor', layout='centered')

st.title('Wine Quality Ensemble Predictor')
st.write('Enter wine chemical properties to predict the wine class using a trained Random Forest ensemble model.')

@st.cache_data
def load_data():
    return pd.read_csv('wine_quality.csv')

@st.cache_resource
def load_models():
    model = joblib.load('random_forest_model.joblib')
    scaler = joblib.load('scaler_pipeline.joblib')
    return model, scaler

wine_df = load_data()
model, scaler = load_models()

feature_names = [col for col in wine_df.columns if col != 'target']
user_input = {}
for feature in feature_names:
    min_val = float(wine_df[feature].min())
    max_val = float(wine_df[feature].max())
    mean_val = float(wine_df[feature].mean())
    user_input[feature] = st.number_input(
        label=feature.replace('_', ' ').title(),
        min_value=min_val,
        max_value=max_val,
        value=mean_val,
        format='%.4f'
    )

if st.button('Predict Wine Class'):
    input_df = pd.DataFrame([user_input])
    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]
    proba = model.predict_proba(scaled_input)[0]

    st.success(f'Predicted wine class: {target_names[prediction]}')
    st.subheader('Prediction probabilities')
    st.write(pd.DataFrame([proba], columns=target_names))

st.sidebar.header('Dataset Summary')
st.sidebar.write('Wine sample count:', len(wine_df))
st.sidebar.write('Features:', len(feature_names))
st.sidebar.write('Model: Random Forest (saved)')

if st.sidebar.checkbox('Show dataset sample'):
    st.sidebar.write(wine_df.head())
