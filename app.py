"""Frontend: streamlit run app.py"""
import pandas as pd
import streamlit as st
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

@st.cache_resource
def load_models():
    df = pd.read_csv("crop_data.csv")   # your file name
    X = df.drop(columns="label")        # your target column
    y = df["label"]
    return {
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()).fit(X, y),
        "Decision Tree": DecisionTreeClassifier(random_state=42).fit(X, y),
    }, list(X.columns)

@st.cache_resource
def load():
    return backend.train()


bundle = load()
st.title('Crop Recommender')
st.caption('Data synthetic hai aur ranges sirf padhai ke liye. Ye kheti ki salah nahi hai.')

inputs = [('nitrogen', 'Nitrogen (kg/ha)', 20.0, 140.0, 80.0),
          ('phosphorus', 'Phosphorus (kg/ha)', 20.0, 140.0, 50.0),
          ('potassium', 'Potassium (kg/ha)', 20.0, 140.0, 45.0),
          ('temperature_c', 'Temperature (C)', 15.0, 40.0, 27.0),
          ('rainfall_mm', 'Rainfall (mm)', 30.0, 300.0, 150.0),
          ('soil_ph', 'Soil pH', 5.0, 8.5, 6.5)]
values = {key: st.slider(label, lo, hi, val) for key, label, lo, hi, val in inputs}

if st.button('Recommend'):
    crop, count, near = backend.recommend(bundle, values)
    st.success(f'Recommended crop: {crop.upper()}')
    st.write(f'{count} of the {len(near)} most similar fields grew {crop}')
    st.dataframe(near, hide_index=True)

with st.expander(f"Model metrics (k = {bundle['k']})"):
    for name, m in bundle['metrics'].items():
        st.subheader(f"{name}: accuracy {m['accuracy']:.1%}")
        st.write('Confusion matrix (rows = actual, columns = predicted)')
        st.dataframe(m['confusion'])
        st.write('Recall:', {c: round(float(r), 3) for c, r in m['recall'].items()})
