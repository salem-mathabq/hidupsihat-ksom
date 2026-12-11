import json
import numpy as np
import streamlit as st

m = json.load(open("som_model.json"))
W = np.array(m["weights"])

GROUPS = {   # cluster: (label, recommended programme)
    0: ("Active and Calm", "Balanced Lifestyle and Wellness Programme (with weight monitoring)"),
    1: ("Healthy Eaters, Less Active", "Beginner Fitness and Physical Activity Programme"),
    2: ("Stressed, Low Exercise", "Stress Management and Guided Exercise Programme"),
    3: ("Young, Poor Diet", "Nutrition and Healthy Eating Programme (with sleep advice)"),
}
FIELDS = {   # name: (min, max, default, step)
    "Age": (20, 60, 35, 1), "BMI": (10.0, 45.0, 25.0, 0.1), "Workout_Freq": (0, 7, 3, 1),
    "Avg_Steps": (0, 20000, 7500, 100), "Monthly_Spend": (0, 500, 150, 5),
    "Stress_Level": (1, 10, 5, 1), "Sleep_Hours": (3.0, 12.0, 6.5, 0.1), "Diet_Quality": (1, 10, 5, 1),
}

st.title("HidupSihat Programme Recommender (KSOM)")
values = [st.number_input(f, *FIELDS[f]) for f in m["features"]]
if st.button("Predict group"):
    z = (np.array(values, dtype=float) - m["mean"]) / m["scale"]
    bmu = int(np.argmin(((W - z) ** 2).sum(axis=1)))     # best matching unit
    c = m["neuron_cluster"][bmu]
    label, programme = GROUPS[c]
    st.success(f"Cluster {c}: {label}")
    st.write("**Recommended programme:**", programme)
    st.caption("A wellness suggestion, not a medical assessment.")
