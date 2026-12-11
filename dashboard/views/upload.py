import sys
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GREEN, require_results, hero, pretty_name, get_models  # noqa: E402
from model_defs import MODEL_DIR, MODEL_LABELS, class_names, models_ready, preprocess  # noqa: E402

hero(
    "Upload a leaf photo",
    "Three models read the same picture. See what each one thinks, and whether it was right.",
)

if not models_ready():
    st.warning(
        "No trained weights found in `dashboard/models/`. The notebook never saved its models, "
        "so run this once from the repo root (after `ImagePreprocessing.ipynb` has made `data/*.npz`):"
    )
    st.code("python dashboard/train_models.py", language="bash")
    st.stop()

results = require_results()
names = class_names()
models = get_models()

left, right = st.columns([1, 1.3], gap="large")

with left:
    uploaded = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png", "bmp"])
    true_label = st.selectbox(
        "What is the real condition? (optional, lets us check the answer)",
        options=["I don't know"] + names,
        format_func=lambda n: n if n == "I don't know" else pretty_name(n),
    )

if uploaded is None:
    with left:
        st.info("Upload a picture to start. Use a close-up photo of one leaf, on a plain background if you can.")
    st.stop()

image = Image.open(uploaded)
with left:
    st.image(image, caption="Your picture", width="stretch")

x = preprocess(image)
predictions = {}
with torch.no_grad():
    for key, model in models.items():
        probs = torch.softmax(model(x), dim=1)[0]
        conf, idx = probs.max(dim=0)
        predictions[key] = (int(idx), float(conf))

with right:
    st.subheader("What each model says")
    cols = st.columns(3)
    for col, key in zip(cols, ["mlp", "cnn", "cnn_dropout"]):
        idx, conf = predictions[key]
        pred_name = names[idx]
        if true_label == "I don't know":
            verdict = '<span class="pill">no answer given</span>'
            card_class = "card"
        elif pred_name == true_label:
            verdict = '<span class="pill">✅ Correct</span>'
            card_class = "card"
        else:
            verdict = '<span class="pill bad">❌ Wrong</span>'
            card_class = "card wrong"
        with col:
            st.markdown(
                f"""<div class="{card_class}">
                <div class="pred-label">{MODEL_LABELS[key]}</div>
                <div class="pred-name">{pretty_name(pred_name)}</div>
                <div>Confidence: <b>{conf:.0%}</b></div>
                <div style="margin-top:.5rem">{verdict}</div>
                </div>""",
                unsafe_allow_html=True,
            )

    if true_label != "I don't know":
        st.markdown(f"**Real condition:** {pretty_name(true_label)}")

    st.subheader("Model scores on the held-out test set")
    st.caption("These scores are from the notebook run (the numbers on the other pages).")
    test_scores = {
        "MLP": results["mlp"]["test_accuracy"],
        "CNN with dropout": results["cnn_dropout"]["test_accuracy"],
    }
    m1, m2, m3 = st.columns(3)
    m1.metric("MLP test accuracy", f"{test_scores['MLP']:.1%}")
    m2.metric("CNN + dropout test accuracy", f"{test_scores['CNN with dropout']:.1%}")
    m3.metric("Guess-the-most-common baseline", f"{results['dataset']['baseline_accuracy_test']:.1%}")

    summary_path = MODEL_DIR / "training_summary.json"
    if summary_path.exists():
        import json

        with open(summary_path) as f:
            retrained = json.load(f)
        st.caption(
            "The weights used for the predictions above were retrained with `dashboard/train_models.py` "
            f"and score a little lower on the same test set: MLP {retrained['mlp']['test_accuracy']:.1%}, "
            f"CNN + dropout {retrained['cnn_dropout']['test_accuracy']:.1%}."
        )

    with st.expander("How to read this"):
        st.write(
            "Each model outputs a score for all 38 classes. The top score is its answer, and the "
            "confidence is that score turned into a percentage. A confident wrong answer is a "
            "sign that the model has learned a shortcut, such as background or lighting, "
            "rather than the disease itself."
        )
        st.caption("Note: a single photo is only one example. The test-set numbers are a better guide to overall quality.")
