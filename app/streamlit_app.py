"""Web demo.  Run:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st
from PIL import Image

from src.model import load_checkpoint
from src.predict import predict_image
from src.utils import get_device, load_config

st.set_page_config(page_title="Camera-Trap Species Detection", page_icon="🦌")
st.title("🦌 Camera-Trap Species Detection")
st.caption("Upload camera-trap photos to identify the species.")

cfg = load_config()


@st.cache_resource
def get_model():
    return load_checkpoint(cfg["model_path"], get_device())


if not Path(cfg["model_path"]).exists():
    st.error("No trained model found. Run `python -m src.train` first.")
    st.stop()

model, classes, img_size = get_model()
files = st.file_uploader("Images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

for f in files or []:
    img = Image.open(f)
    top = predict_image(model, classes, img_size, img, get_device(), topk=5)
    label, conf = top[0]
    c1, c2 = st.columns(2)
    c1.image(img, caption=f.name, use_container_width=True)
    if conf < cfg["conf_threshold"]:
        c2.warning(f"Uncertain (best guess: {label}, {conf:.0%}) - flag for human review")
    else:
        c2.success(f"{label} ({conf:.0%})")
    c2.bar_chart(pd.DataFrame(top, columns=["species", "probability"]).set_index("species"))
