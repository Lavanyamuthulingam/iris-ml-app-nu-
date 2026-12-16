import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import streamlit as st

st.set_page_config(page_title="Iris Species Predictor", page_icon="🌸")


@st.cache_resource
def get_model():
  data = load_iris()
  pipeline = Pipeline([
      ("scaler", StandardScaler()),
      ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
  ])
  pipeline.fit(data.data, data.target)
  return pipeline, data.target_names


model, target_names = get_model()

st.title("🌸 Iris Species Predictor")
st.write("Adjust the sliders on the left to predict the flower species.")

sl = st.sidebar.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1)
sw = st.sidebar.slider("Sepal Width (cm)", 2.0, 4.5, 3.0, 0.1)
pl = st.sidebar.slider("Petal Length (cm)", 1.0, 7.0, 4.3, 0.1)
pw = st.sidebar.slider("Petal Width (cm)", 0.1, 2.5, 1.3, 0.1)

features = np.array([[sl, sw, pl, pw]])
pred_idx = model.predict(features)[0]
probs = model.predict_proba(features)[0]

st.success(f"**Predicted Species:** {target_names[pred_idx].capitalize()}")
st.bar_chart(
    {name.capitalize(): float(p) for name, p in zip(target_names, probs)}
)
