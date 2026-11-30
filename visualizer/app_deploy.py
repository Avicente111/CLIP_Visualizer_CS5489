import pandas as pd
import streamlit as st

import deploy_service as svc


@st.cache_data(ttl=600)
def models():
    return [svc.model_info(tag) for tag in svc.MODELS]


@st.cache_data(ttl=600)
def evaluation(tag):
    return svc.evaluate(tag)


@st.cache_data(ttl=600)
def test_images():
    return svc.test_images(limit=300)


st.set_page_config(page_title="CS5489 retrieval", layout="wide")

info = models()
ready = [m for m in info if m["ready"]]
if not ready:
    st.error("no checkpoint available")
    st.stop()

labels = {m["tag"]: m["label"] for m in info}
tag = st.sidebar.selectbox("Model", [m["tag"] for m in ready], format_func=lambda t: labels[t])
k = st.sidebar.slider("Results", 1, 20, 8)
checkpoint = next(m["checkpoint"] for m in info if m["tag"] == tag) or "zero-shot weights"

st.title("Image retrieval with natural language")
st.caption(f"Direct model inference | device {svc.DEVICE} | checkpoint {checkpoint}")

# Load the image list before rendering tabs so missing dataset files produce
# a useful setup message rather than an HTTP connection error.
try:
    images = test_images()
except FileNotFoundError as err:
    st.error(f"Required dataset file not found: {err}. Add the COCO dataset to the project data directory before launching the application.")
    st.stop()

tab_text, tab_compare, tab_image, tab_eval, tab_models = st.tabs(
    ["Text to image", "Compare models", "Image to text", "Evaluation", "Models"]
)

with tab_text:
    query = st.text_input("Query", "a man cutting a cake")
    if st.button("Search images", type="primary"):
        hits = svc.text_to_image(query=query, tag=tag, k=k)
        st.write(f"{len(hits)} results")
        cols = st.columns(4)
        for i, h in enumerate(hits):
            with cols[i % 4]:
                st.image(str(svc.image_path(h["image_id"])))
                st.write(f"{h['score']:.3f} | image {h['image_id']}")
                st.caption(h["caption"])

with tab_compare:
    query = st.text_input("Query", "a man cutting a cake", key="compare_query")
    if st.button("Compare models", type="primary"):
        for m in ready:
            st.subheader(labels[m["tag"]])
            hits = svc.text_to_image(query=query, tag=m["tag"], k=4)
            cols = st.columns(4)
            for i, h in enumerate(hits):
                with cols[i % 4]:
                    st.image(str(svc.image_path(h["image_id"])))
                    st.write(f"{h['score']:.3f} | image {h['image_id']}")

with tab_image:
    options = {f"{im['image_id']} | {im['caption'][:60]}": im["image_id"] for im in images}
    choice = st.selectbox("Image", list(options))
    if st.button("Describe image", type="primary"):
        image_id = options[choice]
        hits = svc.image_to_text(image_id=image_id, tag=tag, k=k)
        st.image(str(svc.image_path(image_id)))
        for h in hits:
            st.write(f"{h['score']:.3f} | {h['caption']}")

with tab_eval:
    if st.button("Evaluate all models"):
        rows = [dict(model=labels[m["tag"]], **evaluation(m["tag"])) for m in ready]
        st.session_state["eval_rows"] = rows
    rows = st.session_state.get("eval_rows")
    if rows:
        st.dataframe(pd.DataFrame(rows).set_index("model").round(4))

with tab_models:
    df = pd.DataFrame(info).set_index("tag").rename(columns={"wino_group": "wino group (CV)"})
    st.dataframe(df)
