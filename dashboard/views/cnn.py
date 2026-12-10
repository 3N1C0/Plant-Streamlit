import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GREEN, GREEN_MID, GREEN_DARK, require_results, hero  # noqa: E402

R = require_results()

hero(
    "Convolutional Neural Network (CNN)",
    "A CNN slides small filters across the leaf, so it can pick up spots, edges and discoloration "
    "wherever they appear. This is why it beats the MLP here.",
)

c1, c2, c3 = st.columns(3)
c1.metric("Best validation accuracy (with dropout)", f"{R['cnn_dropout']['best_valid']:.1%}")
c2.metric("CNN test accuracy (with dropout)", f"{R['cnn_dropout']['test_accuracy']:.1%}")
c3.metric("Baseline (always guess most common)", f"{R['dataset']['baseline_accuracy_test']:.1%}")

st.subheader("How the CNN is built")
st.markdown(
    """
| Step | Layer | What it does |
|---|---|---|
| 1 | Conv 3→32, 3×3 | Learns 32 small pattern detectors (edges, spots) |
| 2 | BatchNorm + ReLU + MaxPool 2×2 | Steadies training, keeps the strongest signal, halves the size |
| 3 | Conv 32→64, 3×3 | Combines simple patterns into leaf-level patterns |
| 4 | BatchNorm + ReLU + MaxPool 2×2 | Same idea, image is now 16×16 |
| 5 | Flatten, **Dropout 50%** (dropout version only) | Randomly switches off half the neurons during training to stop memorizing |
| 6 | Linear 16,384→38 | One score per disease class |
"""
)

st.subheader("Two CNNs, one choice")
left, right = st.columns(2)
with left:
    st.markdown("#### CNN without dropout")
    st.write(
        f"Reached **{R['cnn']['epochs'][-1]['train']:.1%}** training accuracy but only "
        f"**{R['cnn']['epochs'][-1]['valid']:.1%}** on validation by epoch 15. The gap is overfitting: it learned "
        "the training pictures more than the disease."
    )
with right:
    st.markdown("#### CNN with dropout + early stopping")
    st.write(
        f"Dropout forces the network to use many paths. Training stopped on its own with patience 10, and the "
        f"best weights come from **epoch {R['cnn_dropout']['best_epoch']}**: "
        f"validation **{R['cnn_dropout']['best_valid']:.1%}**, test **{R['cnn_dropout']['test_accuracy']:.1%}**."
    )

st.subheader("Training curves")

tab1, tab2 = st.tabs(["Without dropout (15 epochs)", "With dropout (sampled epochs)"])

with tab1:
    ep = [e["epoch"] for e in R["cnn"]["epochs"]]
    fig = go.Figure()
    fig.add_scatter(x=ep, y=[e["train"] for e in R["cnn"]["epochs"]], mode="lines+markers",
                    name="Training", line=dict(color=GREEN_DARK, width=3))
    fig.add_scatter(x=ep, y=[e["valid"] for e in R["cnn"]["epochs"]], mode="lines+markers",
                    name="Validation", line=dict(color=GREEN_MID, width=3))
    fig.update_layout(template="plotly_white", xaxis_title="Epoch", yaxis_title="Accuracy",
                      yaxis=dict(range=[0, 1.02]), height=380, legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")
    st.caption("Training accuracy reaches 100% while validation sits near 80%. That gap is overfitting.")

with tab2:
    pts = R["cnn_dropout"]["sampled_epochs"]
    fig = go.Figure()
    fig.add_scatter(x=[p["epoch"] for p in pts], y=[p["train"] for p in pts], mode="lines+markers",
                    name="Training", line=dict(color=GREEN_DARK, width=3))
    fig.add_scatter(x=[p["epoch"] for p in pts], y=[p["valid"] for p in pts], mode="lines+markers",
                    name="Validation", line=dict(color=GREEN_MID, width=3))
    fig.add_vline(x=R["cnn_dropout"]["best_epoch"], line_dash="dash", line_color=GREEN,
                  annotation_text=f"best epoch {R['cnn_dropout']['best_epoch']}")
    fig.update_layout(template="plotly_white", xaxis_title="Epoch", yaxis_title="Accuracy",
                      yaxis=dict(range=[0, 1.02]), height=380, legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "The notebook printed only these epochs (1, 5, 10, 15, 20, 25). The dashboard does not "
        "invent the rest. Run `dashboard/train_models.py` for every epoch."
    )

st.subheader("Where the CNN with dropout struggles most")
pc = sorted(R["per_class_test_cnn_dropout"], key=lambda d: d["accuracy"])
worst = pc[:10]
from common import pretty_name  # noqa: E402

fig = go.Figure(go.Bar(
    x=[d["accuracy"] for d in worst],
    y=[pretty_name(d["class"]) for d in worst],
    orientation="h",
    marker_color=[GREEN_MID if d["accuracy"] >= 0.6 else GREEN_DARK for d in worst],
    text=[f"{d['accuracy']:.0%}" for d in worst], textposition="outside",
))
fig.update_layout(template="plotly_white", xaxis=dict(range=[0, 1.1], tickformat=".0%"),
                  yaxis=dict(autorange="reversed"), height=420, margin=dict(l=10, r=10))
st.plotly_chart(fig, width="stretch")

st.info(
    f"**Most mixed up:** {pretty_name(R['most_mixed_up']['real'])} was read as "
    f"{pretty_name(R['most_mixed_up']['predicted'])} **{R['most_mixed_up']['count']} times**. "
    "Both are leaf-spot diseases on corn, and they look alike at 64×64 pixels."
)
