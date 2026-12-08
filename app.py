from pathlib import Path
import json
import pandas as pd
import streamlit as st
from PIL import UnidentifiedImageError
from utils.preprocessing import read_image
from utils.prediction import load_model, predict, recommendation

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="SmartBin AI", page_icon="♻️", layout="wide")
st.markdown("""<style>
.stApp {background: #f5f8f6;}
h1,h2,h3 {color:#153e32;}
div.stButton > button {background:#167b56;color:white;border:0;border-radius:10px;}
[data-testid="stMetric"] {background:white;padding:20px;border:1px solid #dce7df;border-radius:14px;}
</style>""", unsafe_allow_html=True)
@st.cache_resource
def cached_model(name, signature):
    return load_model(name, ROOT / "models")

def model_files(name):
    names = ["vgg16_waste_model.keras", "vgg16_class_names.json"] if name == "VGG-16" else ["yolov8_best.pt"]
    return [ROOT / "models" / n for n in names]

with st.sidebar:
    st.title("♻️ SmartBin AI")
    st.caption("A smarter start to waste segregation")
    page = st.radio("Navigate", ["Classify Waste", "Model Performance", "About & Setup"])
    st.divider()
    for name in ["VGG-16", "YOLOv8"]:
        ready = all(p.is_file() for p in model_files(name))
        st.write(f"{'🟢' if ready else '⚪'} {name}: {'files available' if ready else 'training required'}")
    st.caption("Local inference • Images are processed in memory")

st.title("SmartBin AI")
st.write("AI-Driven Smart Waste Segregation System")
st.divider()
if page == "Classify Waste":
    st.subheader("Give waste a better destination")
    st.write("Upload one clear waste image, choose a model, and discover its predicted material category.")
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        uploaded = st.file_uploader("Upload waste image", type=["jpg", "jpeg", "png"])
        image = None
        if uploaded:
            try:
                if uploaded.size > 10 * 1024 * 1024:
                    raise ValueError("Please use an image smaller than 10 MB.")
                image = read_image(uploaded)
                st.image(image, caption="Your uploaded image", width="stretch")
            except (ValueError, UnidentifiedImageError, OSError) as error:
                st.error(str(error) or "This image could not be read. Please try another file.")
    with right:
        st.subheader("Prediction")
        name = st.selectbox("Select model", ["VGG-16", "YOLOv8"])
        files = model_files(name)
        missing = [p.name for p in files if not p.is_file()]
        if missing:
            st.info("This model is not trained yet. Run notebooks/training.ipynb in Colab and copy the exported models into the models folder.")
            st.caption("Required: " + ", ".join(missing))
        if st.button("Classify image", disabled=image is None or bool(missing), width="stretch"):
            try:
                signature = tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in files)
                with st.spinner("Analyzing your image…"):
                    model, classes = cached_model(name, signature)
                    category, score, top = predict(image, name, model, classes)
                st.success("Prediction complete")
                st.caption("Model used: " + name)
                st.metric("Predicted waste", category)
                st.metric("Confidence", f"{score * 100:.1f}%")
                st.progress(min(1.0, max(0.0, score)))
                st.write("**Recommended action**")
                st.write(recommendation(category))
                with st.expander("Top three predictions"):
                    table = pd.DataFrame(top)
                    table["Score"] = table["Score"].map(lambda x: f"{100*x:.1f}%")
                    st.dataframe(table, hide_index=True, width="stretch")
                st.caption("Model confidence is a score, not a guarantee. Mixed waste and unfamiliar objects may be misclassified.")
            except ImportError:
                st.error("Install model dependencies: python -m pip install -r requirements-models.txt")
            except Exception as error:
                st.error("Prediction could not complete. Check your trained model files and dependencies.")
                with st.expander("Technical details"):
                    st.code(str(error))
        elif image is None:
            st.caption("Upload an image to get started.")
elif page == "Model Performance":
    st.subheader("Compare measured performance")
    file = ROOT / "results" / "model_metrics.json"
    if not file.exists():
        st.info("No evaluation results yet. Train and evaluate both models in the notebook, then copy its results folder here.")
    else:
        try:
            metrics = json.loads(file.read_text())
            table = pd.DataFrame(metrics).T
            st.dataframe(table.style.format("{:.2%}"), width="stretch")
            st.bar_chart(table[["accuracy", "f1"]])
            winner = table["f1"].idxmax()
            st.write(f"Highest macro F1-score on the saved test evaluation: **{winner}**")
            for name in ["vgg16", "yolov8"]:
                for suffix in ["confusion_matrix", "training_curves"]:
                    plot = ROOT / "results" / f"{name}_{suffix}.png"
                    if plot.exists():
                        st.image(str(plot), caption=f"{name.upper()} — {suffix.replace('_', ' ')}")
        except Exception:
            st.error("The results file is invalid. Export results again from the training notebook.")
else:
    st.subheader("A simple college mini project")
    st.write("Two transfer learning classifiers learn RealWaste material categories. Both use the same training, validation and test image lists. The website uses the trained files for genuine predictions.")
    st.markdown("**Quick start**")
    st.code("python -m pip install -r requirements.txt\npython -m streamlit run app.py", language="bash")
    st.write("For predictions, also install requirements-models.txt and export trained files from the included Colab notebook.")
    st.write("VGG-16 uses 224 × 224 RGB images followed by Keras VGG preprocessing. YOLOv8 uses the Ultralytics classification preprocessing internally.")
    st.caption("This version classifies images. Physical bin automation and collection routing are future extensions.")
st.divider()
st.caption("SmartBin AI • Student mini project • VGG-16 + YOLOv8 classification")
