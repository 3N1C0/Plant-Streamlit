import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GREEN, GREEN_MID, GREEN_DARK, require_results, hero, pretty_name  # noqa: E402

R = require_results()
D = R["dataset"]

hero(
    "PlantAI: spotting plant disease from a photo",
    "Can a neural network tell which disease a leaf has, out of 38 classes? Our group compared a simple "
    "baseline, an MLP and two CNNs on the same pictures.",
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Pictures in PlantVillage", f"{D['raw_images_total']:,}")
c2.metric("Pictures we used", f"{D['total_kept']:,}")
c3.metric("Disease classes", R["n_classes"])
c4.metric("Best test accuracy", f"{R['cnn_dropout']['test_accuracy']:.1%}")

st.subheader("The question and why it matters")
st.write(
    "The goal is to name the **specific disease** (38 classes) rather than just *healthy vs. diseased*. "
    "A two-class model would not help a farmer decide what to treat. The long-term idea is to watch crops "
    "in the field, catch disease early, and cut the waste and losses that follow."
)

st.subheader("The data")
st.write(
    f"PlantVillage has {D['raw_images_total']:,} labelled leaf photos. The classes are very uneven, "
    "with some having over 1,600 pictures and others far fewer. To keep the comparison fair, we took "
    f"at most **{D['subset_per_class']} pictures per class** at random (seed 301), resized everything to "
    f"**{D['img_size']}×{D['img_size']}**, and split it into train **{D['train']:,}**, validation "
    f"**{D['valid']:,}** and test **{D['test']:,}** pictures. The split is stratified, so every class appears in "
    "each part in the same proportion."
)

raw = sorted(R["raw_counts"], key=lambda d: -d["raw_images"])
fig = go.Figure(go.Bar(
    x=[pretty_name(d["class"]) for d in raw],
    y=[d["raw_images"] for d in raw],
    marker_color=[GREEN_DARK if d["raw_images"] > 152 else GREEN_MID for d in raw],
))
fig.add_hline(y=152, line_dash="dash", line_color=GREEN,
              annotation_text="kept per class: 152", annotation_position="top right")
fig.update_layout(template="plotly_white", title="Original pictures per class (before the cap)",
                  xaxis=dict(tickangle=-60, tickfont=dict(size=9)), yaxis_title="Pictures",
                  height=440, margin=dict(b=160))
st.plotly_chart(fig, width="stretch")

st.subheader("Model comparison (test set)")
comp = go.Figure(go.Bar(
    x=["Baseline: always most common", "MLP", "CNN with dropout"],
    y=[D["baseline_accuracy_test"], R["mlp"]["test_accuracy"], R["cnn_dropout"]["test_accuracy"]],
    marker_color=["#a5d6a7", GREEN_MID, GREEN_DARK],
    text=[f"{v:.1%}" for v in [D["baseline_accuracy_test"], R["mlp"]["test_accuracy"],
                               R["cnn_dropout"]["test_accuracy"]]],
    textposition="outside",
))
comp.update_layout(template="plotly_white", yaxis=dict(range=[0, 1], tickformat=".0%"), height=360)
st.plotly_chart(comp, width="stretch")

st.write(
    "A model that always guesses the most common class gets about 2.5%. The MLP reaches about 49%. "
    "The CNN with dropout reaches about 82%, the best of the three, which fits our expectation that "
    "looking at local patterns helps on leaf images."
)

st.subheader("What the team did")
st.markdown(
    """
- **MLP baseline:** flattened pixels, two hidden layers (Wesley).
- **CNN without dropout:** overfit, with training at 100% and validation near 79% (Elias).
- **CNN with dropout:** best validation and test scores, with early stopping (Kosta).
- **Image preparation:** capping each class to the same size, with help from Professor Bieri.
"""
)

st.subheader("Limits to keep in mind")
st.warning(
    "PlantVillage photos are taken on plain backgrounds, under even light. Noyan (2022) showed that models "
    "trained on it can learn the background and do worse on real field photos. Accuracy here is an "
    "estimate for lab-style pictures, not a promise for a farm."
)
st.markdown(
    """
- Pictures are shrunk to 64×64, so fine detail on small spots is lost.
- Only 152 pictures per class, so rare diseases are weak spots.
- Some classes look almost identical (for example two corn leaf-spot diseases).
"""
)

st.subheader("Next steps")
st.markdown(
    """
- Collect our own field photos and test the models on them.
- Try a deeper CNN or pretrained weights, with data augmentation (rotation, brightness).
- Pair the classifier with a remedy guide so a farmer sees both the diagnosis and what to do.
"""
)
st.caption(
    "Data: Mohanty, Hughes & Salathé (2016), PlantVillage, CC BY-SA 3.0. "
    "Bias: Noyan (2022), arXiv:2206.04374."
)
