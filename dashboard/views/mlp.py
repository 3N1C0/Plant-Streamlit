import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GREEN, GREEN_MID, GREEN_DARK, require_results, hero  # noqa: E402

R = require_results()

hero(
    "Multilayer Perceptron (MLP)",
    "The MLP is our first real model. It sees every pixel as one long list of numbers, "
    "so it has no idea which pixels sit next to each other.",
)

c1, c2, c3 = st.columns(3)
c1.metric("Test accuracy", f"{R['mlp']['test_accuracy']:.1%}")
c2.metric("Validation accuracy (epoch 15)", f"{R['mlp']['epochs'][-1]['valid']:.1%}")
c3.metric("Parameters", f"{R['mlp']['params']:,}")

st.subheader("How it works")
st.markdown(
    """
1. **Flatten:** each 64×64 colour picture becomes one vector of 3 × 64 × 64 = **12,288** numbers.
2. **Hidden layer 1:** 512 neurons with ReLU, so it can combine pixel values.
3. **Hidden layer 2:** 128 neurons with ReLU.
4. **Output:** 38 scores, one per plant disease. The highest score wins.

Pixels are scaled from 0–255 down to 0–1 before going in. The model is trained with Adam (learning rate 0.001),
batch size 32, and cross-entropy loss, for 15 epochs.
"""
)

st.warning(
    "**Why it struggles:** moving a spot one pixel to the right looks like a completely different input "
    "to an MLP. It has to learn each position separately, with 4,044 training pictures. That is "
    "not enough, so it guesses much less accurately than the CNN."
)

st.subheader("Training curves")
ep = [e["epoch"] for e in R["mlp"]["epochs"]]
fig = go.Figure()
fig.add_scatter(x=ep, y=[e["train"] for e in R["mlp"]["epochs"]], mode="lines+markers",
                name="Training", line=dict(color=GREEN_DARK, width=3))
fig.add_scatter(x=ep, y=[e["valid"] for e in R["mlp"]["epochs"]], mode="lines+markers",
                name="Validation", line=dict(color=GREEN_MID, width=3))
fig.update_layout(template="plotly_white", title="MLP accuracy by epoch", xaxis_title="Epoch",
                  yaxis_title="Accuracy", yaxis=dict(range=[0, 1]), height=400,
                  legend=dict(orientation="h", y=1.12))
st.plotly_chart(fig, width="stretch")

st.subheader("What the numbers say")
st.write(
    f"Training accuracy climbed to **{R['mlp']['epochs'][-1]['train']:.1%}** and validation to "
    f"**{R['mlp']['epochs'][-1]['valid']:.1%}**. Validation was still creeping up at epoch 15, "
    "so it had not fully levelled off, but it stayed far behind the CNN."
)

comp = go.Figure(go.Bar(
    x=["Always guess most common", "MLP", "CNN with dropout"],
    y=[R["dataset"]["baseline_accuracy_test"], R["mlp"]["test_accuracy"], R["cnn_dropout"]["test_accuracy"]],
    marker_color=["#a5d6a7", GREEN_MID, GREEN_DARK],
    text=[f"{v:.1%}" for v in [R["dataset"]["baseline_accuracy_test"], R["mlp"]["test_accuracy"],
                               R["cnn_dropout"]["test_accuracy"]]],
    textposition="outside",
))
comp.update_layout(template="plotly_white", title="Test accuracy, all three approaches",
                   yaxis=dict(range=[0, 1], tickformat=".0%"), height=380)
st.plotly_chart(comp, width="stretch")
st.caption("Test set: 866 pictures the models never trained or tuned on.")
