"""Web page: streamlit run app.py"""

import streamlit as st

from model import chance_of_placement, load, train

st.set_page_config(page_title="Placement predictor")
model = st.cache_resource(train)()
x, _ = load()

st.title("Placement predictor")
cgpa = st.slider("CGPA", float(x.cgpa.min()), float(x.cgpa.max()), 6.5, 0.1)
iq = st.slider("IQ", int(x.iq.min()), int(x.iq.max()), 120)

chance = chance_of_placement(model, cgpa, iq)
st.metric("Chance of placement", f"{chance:.0%}")
st.progress(chance)
st.caption("Trained on 100 example students for learning. Real placement depends on skills, projects and interviews too.")
