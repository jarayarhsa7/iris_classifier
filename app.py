# app.py
import streamlit as st
import joblib
import numpy as np
import pandas as pd

@st.cache_resource
def load_model(path="model.joblib"):
    data = joblib.load(path)
    return data['pipeline'], data['feature_names'], data['target_names']

pipe, feature_names, target_names = load_model()

st.set_page_config(page_title="Iris Classifier", layout="centered")
st.title("Iris Flower Classifier 🌸")
st.write("Enter measurements and click Predict.")

clean_names = [n.replace(" (cm)", "") for n in feature_names]
min_max = {
    "sepal length": (4.0, 8.0),
    "sepal width": (2.0, 4.5),
    "petal length": (1.0, 7.0),
    "petal width": (0.0, 2.5)
}

st.sidebar.header("Input features")
inputs = []
for name in clean_names:
    mn, mx = min_max.get(name, (0.0, 10.0))
    val = st.sidebar.slider(name.title(), float(mn), float(mx), float((mn+mx)/2), step=0.1)
    inputs.append(val)

if st.checkbox("Show input values"):
    df_inputs = pd.DataFrame([inputs], columns=[n.title() for n in clean_names])
    st.write(df_inputs)

if st.button("Predict"):
    X = np.array(inputs).reshape(1, -1)
    pred_class_idx = pipe.predict(X)[0]
    pred_name = target_names[pred_class_idx]
    probs = pipe.predict_proba(X)[0]

    st.subheader("Prediction")
    st.write(f"**Predicted class:** {pred_name} (index {int(pred_class_idx)})")

    prob_df = pd.DataFrame({
        "class": target_names,
        "probability": probs
    })
    st.write(prob_df)

    st.subheader("Class probabilities")
    st.bar_chart(prob_df.set_index("class"))

    st.info(f"Model confidence: {probs[pred_class_idx]*100:.1f}%")

st.markdown("---")
st.caption("Model: StandardScaler + RandomForest (sklearn iris dataset)")
