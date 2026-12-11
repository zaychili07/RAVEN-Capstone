"""RAVEN mathematics capstone: an archive-grounded, interactive presentation.

The mathematics exhibits use illustrative inputs. An optional volume lab runs
numerical analyses on supplied images. Historical results are read from aggregate
archived records; no trained RAVEN provider is executed.
"""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from illustrations import (
    evidence_states, fractional_pool_weights, haar_basis, haar_decompose,
    haar_reconstruct, huber_loss, pair_interactions, pairwise_auc, synthetic_pattern,
)
from synthetic_phantom import (
    image_at, make_observation_masks, make_phantom,
    render_masked_slice, render_source_slice,
)
from volume_page import render_volume_analysis

ROOT = Path(__file__).resolve().parent
PUBLIC = json.loads((ROOT / "data/public_metrics.json").read_text())
VERIFIED = json.loads((ROOT / "data/verified_results.json").read_text())
CONTENT = json.loads((ROOT / "data/presentation.json").read_text())
TARGETS = pd.read_csv(ROOT / "data/d16_target_results.csv")
STAGES = {x["stage"]: x for x in VERIFIED["stages"]}
BLUE, TEAL, GOLD, RED = "#8bbcff", "#7dd5bd", "#efbc75", "#f398a3"

st.set_page_config(page_title="RAVEN · See Beyond the Slice", page_icon="🦅", layout="wide")
st.markdown((ROOT / "assets/style.html").read_text(), unsafe_allow_html=True)

PAGES = ["Mission Control", "The Research Story", "How RAVEN Works", "The Mathematics",
         "3D Evidence", "Volume Analysis", "Measured Results", "What We Learned", "Research Frontier",
         "Sources & Presentation"]
if "section" not in st.session_state:
    st.session_state.section = PAGES[0]


def navigate(delta: int):
    index = PAGES.index(st.session_state.section)
    st.session_state.section = PAGES[max(0, min(len(PAGES) - 1, index + delta))]


with st.sidebar:
    st.markdown("## RAVEN")
    st.caption("PROJECT SIXTH SENSE")
    section = st.radio("Presentation chapters", PAGES, key="section", label_visibility="collapsed")
    st.divider()
    notes = st.toggle("Show presenter notes", value=False, key="presenter_notes")
    st.caption("Isaiah Washington\n\nApplied Mathematics & Data Science")
    st.caption("Research history · mathematics · live volume analysis")
    st.progress((PAGES.index(section) + 1) / len(PAGES))


def chart(fig: go.Figure, height=400):
    fig.update_layout(
        template="plotly_dark", height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e5edf9", family="Arial"),
        margin=dict(l=20, r=20, t=45, b=30),
        legend=dict(orientation="h", y=-0.2),
    )
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def source(*keys):
    names = [f"[{k}] {CONTENT['sources'][k]['short']}" for k in keys]
    st.caption("Sources: " + " · ".join(names))


def note(text):
    if notes:
        with st.expander("Presenter notes", expanded=True):
            st.write(text)


def badge(label, kind="blue"):
    st.markdown(f'<span class="pill {escape(kind)}">{escape(label)}</span>', unsafe_allow_html=True)


def hero(title, description, kicker="MATHEMATICS CAPSTONE · PROJECT SIXTH SENSE"):
    st.markdown(
        f'<section class="hero"><div class="hero-kicker">{escape(kicker)}</div>'
        f'<h1>{escape(title)}</h1><p>{escape(description)}</p></section>',
        unsafe_allow_html=True,
    )


def takeaway(text):
    st.markdown(f'<div class="takeaway">{escape(text)}</div>', unsafe_allow_html=True)


def home():
    hero("See Beyond the Slice.",
         "RAVEN — Radiologic Analysis of Volumetric Evidence Network. "
         "A mathematical investigation of how to reconstruct, represent, and evaluate three-dimensional MRI evidence.")
    st.caption("ISAIAH WASHINGTON · APPLIED MATHEMATICS & DATA SCIENCE · DECEMBER 2026")
    a, b, c, d = st.columns(4)
    a.metric("Study archive", "4,407")
    b.metric("MRI series", "24,371")
    c.metric("Target outputs", "12")
    d.metric("R5 public macro-AUC", "0.549")
    st.caption("Archive counts are structural EDA findings. The R5 score is the owner-reported competition result, recorded in the October 30 retrospective.")
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("The question behind RAVEN")
        st.write("How can a system learn from heterogeneous MRI examinations while retaining the location, identity, missingness, and uncertainty of the evidence?")
        st.write("RAVEN began with the structure of the data: studies contain different numbers and kinds of series; arrays have physical geometry; and labels do not describe every available study.")
        takeaway("Reconstruct the evidence before judging what it means.")
    with right:
        with st.container(border=True):
            st.markdown("### What this presentation shows")
            st.markdown("1. **The research story** — the problem and the development sequence.\n2. **The mathematics** — geometry, representation, interactions, learning, and evaluation.\n3. **The evidence** — measured results and what they established.")
            st.caption("Interactive exhibits explain the equations. The Volume Analysis chapter applies them to a supplied image. Historical experiment results retain their original evaluation context.")
    source("C1", "D1", "R1")
    note("Open with the scientific question. Explain that RAVEN is the complete evidence system, while a neural network is one replaceable component. The project’s mathematical contribution includes representing what is known and what remains unresolved, as well as fitting predictors.")


def story():
    hero("A project built by testing assumptions.", "From the first evidence census to the competition and external-data investigation.", "RAVEN · THE RESEARCH STORY")
    for item in CONTENT["timeline"]:
        left, right = st.columns([1, 4])
        with left:
            st.markdown(f"**{item['date']}**")
            badge(item["stage"], "gold" if item.get("research_only") else "blue")
        with right:
            st.markdown(f"### {item['title']}")
            st.write(item["body"])
            st.caption(item["meaning"])
        st.divider()
    source("C0", "C1", "D1", "M1", "R1", "R2", "O1")
    note("This chronology follows the dates inside the records. A file uploaded again in October can still describe a September state. The spatial prototypes, the report-evidence branch, and the scored competition branch are related research strands, not one continuously adopted model.")


def architecture():
    hero("From examination to evidence.", "Physical reconstruction, learned observation, and evaluation have distinct responsibilities.", "RAVEN · ARCHITECTURE")
    stages = [
        ("01", "Establish the source", "Preserve the study–series–instance hierarchy and acquisition context."),
        ("02", "Reconstruct physical space", "Order slices using measured positions and orientations; retain each native series."),
        ("03", "Represent and observe", "Create a traceable working representation and use a bounded 3D provider."),
        ("04", "Form target evidence", "Keep the twelve target scores, missing evidence, and conflicts identifiable."),
        ("05", "Evaluate and report", "Assess each target and serialize the authorized study-level outputs."),
    ]
    for number, title, body in stages:
        with st.container(border=True):
            st.markdown(f"### {number} · {title}")
            st.write(body)
    st.latex(r"\mathbf{p}(S)=\bigl(p_1(S),\ldots,p_{12}(S)\bigr),\qquad p_t(S)\in[0,1]")
    st.write("Several abnormalities can occur in the same study. These are twelve separate target confidences; they do not have to add up to one.")
    st.caption("This is the architectural contract. It does not assert that every planned intelligence office is a trained component in the scored R5 model.")
    with st.expander("The twelve targets"):
        st.dataframe(pd.DataFrame(CONTENT["target_families"]), hide_index=True, width="stretch")
    with st.expander("The canonical intelligence offices"):
        st.dataframe(pd.DataFrame(CONTENT["offices"]), hide_index=True, width="stretch")
        st.write("The September 24 charter deferred I09 multi-series integration until a first series-level baseline existed. A proposed interaction formula does not establish that I09 was adopted.")
    source("C1", "D1")
    note("A DICOM reconstruction, a model-ready tensor, a provider feature vector, a target confidence, and a competition CSV are different objects. That distinction explains why successfully decoding an image is not evidence of diagnostic performance.")


MATH_TOPICS = ["1 · Physical geometry", "2 · Spatial information and Haar coefficients",
               "3 · Exact pair interactions", "4 · Learning from observed evidence",
               "5 · AUC and the evaluation calculation", "6 · Evidence-preserving precision"]


def math_geometry():
    badge("Geometry used in the research")
    st.subheader("Array indices acquire meaning in physical space")
    st.latex(r"\mathbf p(i,j,k)=\mathbf S_k+i\,\Delta_c\mathbf X+j\,\Delta_r\mathbf Y")
    st.latex(r"\mathbf n=\frac{\mathbf X\times\mathbf Y}{\|\mathbf X\times\mathbf Y\|},\qquad d_k=\mathbf n^\top\mathbf S_k")
    st.write("Sₖ is the first pixel’s position on slice k. X and Y are direction vectors; Δc and Δr are column and row spacing in millimetres. The projected positions dₖ determine ordering along the slice normal.")
    a, b, c = st.columns(3)
    dc = a.slider("Column spacing (mm)", 0.3, 2.0, 0.7, 0.1)
    dr = b.slider("Row spacing (mm)", 0.3, 2.0, 0.7, 0.1)
    dz = c.slider("Slice-centre spacing (mm)", 0.5, 6.0, 3.0, 0.5)
    angle = st.slider("Illustrative obliquity (degrees)", 0, 60, 20)
    theta = np.deg2rad(angle)
    xdir = np.array([1., 0., 0.])
    ydir = np.array([0., np.cos(theta), np.sin(theta)])
    normal = np.cross(xdir, ydir)
    fig = go.Figure()
    ii, jj = np.meshgrid(np.arange(6), np.arange(6))
    for k in range(5):
        p = k * dz * normal + ii[..., None] * dc * xdir + jj[..., None] * dr * ydir
        fig.add_trace(go.Scatter3d(x=p[..., 0].ravel(), y=p[..., 1].ravel(), z=p[..., 2].ravel(),
            mode="markers", name=f"slice {k}", marker=dict(size=4), hovertemplate="x=%{x:.2f} mm<br>y=%{y:.2f} mm<br>z=%{z:.2f} mm<extra></extra>"))
    fig.update_layout(scene=dict(xaxis_title="x (mm)", yaxis_title="y (mm)", zaxis_title="z (mm)", aspectmode="data"))
    chart(fig, 430)
    st.caption("Procedural coordinate demonstration. The array shape stays fixed while its physical extent and orientation change. Regular spacing is assumed only for this illustration.")
    takeaway("Slice number is an index. Position, direction, and spacing define the physical observation.")
    st.write("RAVEN’s records distinguish reconstructing one series from aligning different series. Equal array coordinates, successful registration termination, or a common voxel size do not establish anatomical correspondence.")
    source("D1", "M1", "X1")


def math_haar():
    badge("Implemented, synthetic-tested readout prototype", "gold")
    st.subheader("Retain spatial variation beyond a global average")
    st.latex(r"W_{ai}=\frac{\operatorname{length}\left([aN/4,(a+1)N/4]\cap[i,i+1]\right)}{N/4}")
    st.write("Fractional cell overlap creates four equal-volume bins per axis, including when the original axis length is odd. Three separable pooling operations produce a 4 × 4 × 4 lattice.")
    st.latex(r"u=Bh,\qquad BB^\top=I,\qquad h=B^\top u,\qquad \|h\|_2^2=\|u\|_2^2")
    st.latex(r"64\ \text{coefficients}=1\ \text{global}+7\ \text{coarse}+56\ \text{finer}")
    a, b = st.columns(2)
    label = a.selectbox("Illustrative spatial pattern", ["Localized", "Two regions", "Diffuse"])
    zi = b.slider("Lattice slice", 0, 3, 1)
    kinds = {"Localized": "localized", "Two regions": "two_regions", "Diffuse": "diffuse"}
    cube = synthetic_pattern(kinds[label])
    coeff = haar_decompose(cube)
    glob, coarse, full = [haar_reconstruct(coeff, level=v) for v in ["global", "coarse", "full"]]
    fig = make_subplots(rows=1, cols=3, subplot_titles=["Original lattice", "Global coefficient only", "Global + coarse coefficients"])
    for col, arr in enumerate([cube, glob, coarse], 1):
        fig.add_trace(go.Heatmap(z=arr[zi], coloraxis="coloraxis", hovertemplate="value=%{z:.3f}<extra></extra>"), row=1, col=col)
    fig.update_layout(coloraxis=dict(colorscale="Viridis", cmin=float(min(cube.min(), coarse.min())), cmax=float(cube.max())), showlegend=False)
    chart(fig, 330)
    q1, q2, q3 = st.columns(3)
    q1.metric("Original lattice mean", f"{cube.mean():.4f}")
    q2.metric("Full inverse error", f"{np.max(np.abs(full-cube)):.1e}")
    q3.metric("Energy identity error", f"{abs(np.sum(cube**2)-np.sum(coeff**2)):.1e}")
    st.caption("The energy identity applies to the 64-cell pooled lattice. Pooling may already have discarded source detail; the transform cannot restore that earlier loss.")
    with st.expander("Inspect the fractional pooling weights"):
        n = st.slider("Input-axis length", 4, 15, 7)
        w = fractional_pool_weights(n)
        st.dataframe(pd.DataFrame(w, index=[f"bin {i}" for i in range(4)]), width="stretch")
        st.latex(r"\sum_i W_{ai}=1,\qquad \frac14\sum_aW_{ai}=\frac1N")
    with st.expander("Prototype parameter counts"):
        st.dataframe(pd.DataFrame({"Head": ["Coarse additive", "Coarse interaction", "Multiresolution additive", "Multiresolution interaction"], "Parameters": [860, 940, 3548, 4076]}), hide_index=True)
        st.caption("October 3 prototype head counts, excluding its encoder; C=32, projection dimension 4, interaction rank 2. These are not the R5 model size.")
    source("M1")


def math_interactions():
    badge("Exact algebra in the synthetic-tested prototype", "gold")
    st.subheader("Model joint effects without enumerating every product")
    st.latex(r"z_t=z_{t,\mathrm{global}}+\sum_j M_{tj}+\sum_{j<k} I_{tjk}")
    st.latex(r"I_{tjk}=\sum_r\gamma_{tr}v_{rj}v_{rk}")
    st.latex(r"\sum_{j<k}I_{tjk}=\frac12\sum_r\gamma_{tr}\left[\left(\sum_jv_{rj}\right)^2-\sum_jv_{rj}^2\right]")
    st.write("The square of a sum contains every cross-product twice. Subtracting the squared individual terms removes self-pairs. The remaining half is exactly the unordered pair sum.")
    a, b = st.columns(2)
    amp = a.slider("Illustrative feature strength", -2.0, 2.0, 1.0, 0.1)
    gamma = b.slider("Interaction gain", -2.0, 2.0, 0.8, 0.1)
    v = np.array([[amp, 0.5, -0.8, 1.2], [0.3, -0.6, amp, 0.4]])
    out = pair_interactions(v, np.array([gamma, 0.4]))
    fig = go.Figure(go.Heatmap(z=out["pair_matrix"], x=["A", "B", "C", "D"], y=["A", "B", "C", "D"], colorscale="RdBu", zmid=0, text=np.round(out["pair_matrix"], 3), texttemplate="%{text}"))
    fig.update_layout(title="Illustrative pair contributions · one triangle counts each pair once")
    chart(fig, 340)
    a, b, c = st.columns(3)
    a.metric("Explicit pair sum", f"{out['direct_sum']:.5f}")
    b.metric("Factorized sum", f"{out['factorized_sum']:.5f}")
    c.metric("Difference", f"{abs(out['direct_sum']-out['factorized_sum']):.1e}")
    st.latex(r"\phi_j=M_j+\frac12\sum_{k\ne j}I_{jk},\qquad \sum_j\phi_j=z-z_{\mathrm{global}}")
    st.write("Allocating half of each pair to each participating feature gives an exact accounting of the model’s score. This is a mathematical allocation convention, not proof that a region caused an abnormality.")
    st.caption("The archived 63-detail prototype has 1,953 unordered feature pairs. This four-feature illustration shows the same algebra with readable numbers.")
    source("M1")


def math_learning():
    badge("Learning formulation and executed D15 pilot")
    st.subheader("Learn from deliberately hidden observations")
    st.latex(r"\mathcal L_{\mathrm{source}}=\frac{\sum_i O_iM_i\,\rho_\delta(e_i)}{\sum_i O_iM_i},\qquad e_i=\frac{\widehat x_i-x_i}{\sigma_{a(i)}}")
    st.write("O marks genuinely observed source support. M marks values deliberately withheld for learning. An absent observation is not a training target, and an observed zero is not automatically absent.")
    st.latex(r"\rho_\delta(e)=\begin{cases}\frac12e^2,&|e|\le\delta,\\\delta\left(|e|-\frac12\delta\right),&|e|>\delta.\end{cases}")
    delta = st.slider("Illustrative Huber transition δ", 0.2, 3.0, 1.0, 0.1)
    e = np.linspace(-4, 4, 241)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=e, y=huber_loss(e, delta), name="Huber", line=dict(color=TEAL, width=3)))
    fig.add_trace(go.Scatter(x=e, y=0.5*e**2, name="Half squared error", line=dict(color=GOLD, dash="dot")))
    fig.update_layout(xaxis_title="Normalized residual e", yaxis_title="Loss")
    chart(fig, 360)
    st.caption("The slider illustrates the standard loss shape. It does not change or rerun a historical RAVEN experiment.")
    st.latex(r"\mathcal L_{\mathrm{series}}=\frac{\sum_{\text{cores }c}\sum_{i\in c\cap T}\rho(e_i)}{|T|}")
    st.write("The later source-learning work used disjoint cores, context halos, visible-only normalization, and a whole-series target denominator. Context overlap must not count a target twice.")
    a, b, c = st.columns(3)
    a.metric("D15 accepted updates", "81")
    b.metric("Seeds × active arms × series", "3 × 3 × 9")
    c.metric("Classification-head updates", "0")
    takeaway("Reconstruction learning and disease ranking are separate experiments. D16 measured whether the learned representation helped the downstream task.")
    source("M2", "M3", "R2")


def math_auc():
    badge("The reported ranking metric")
    st.subheader("What an AUC actually measures")
    st.latex(r"\mathrm{AUC}=\frac{1}{n_+n_-}\sum_{i\in P}\sum_{j\in N}\left[\mathbf1(s_i>s_j)+\frac12\mathbf1(s_i=s_j)\right]")
    st.write("Choose one labeled positive and one labeled negative. AUC measures how often the positive receives the higher score, with half credit for ties.")
    boost = st.slider("Move one illustrative positive score", 0.0, 1.0, 0.7, 0.05)
    positives, negatives = np.array([0.45, boost, 0.9]), np.array([0.2, 0.5, 0.8])
    auc, wins = pairwise_auc(positives, negatives)
    a, b = st.columns([1, 2])
    with a:
        st.metric("Illustrative AUC", f"{auc:.3f}")
        st.write(f"Positive scores: {positives.round(2).tolist()}")
        st.write(f"Negative scores: {negatives.round(2).tolist()}")
    with b:
        fig = go.Figure(go.Heatmap(z=wins, x=["N1", "N2", "N3"], y=["P1", "P2", "P3"], zmin=0, zmax=1, colorscale="Teal", text=wins, texttemplate="%{text}"))
        fig.update_layout(title="Every positive–negative comparison")
        chart(fig, 300)
    st.caption("Illustrative scores only. This example is not included in any historical RAVEN metric.")
    st.subheader("D16’s exact order of calculation")
    st.latex(r"\overline s^{(a)}_{it}=\frac13\sum_{r=1}^3s^{(a,r)}_{it}")
    st.latex(r"M^{(a)}=\frac13\sum_{f=1}^3\left[\frac1{12}\sum_{t=1}^{12}\operatorname{AUC}(y_{ft},\overline s^{(a)}_{ft})\right]")
    st.write("Average scores across the three seeds first. Compute each target’s AUC inside each original fold. Average all twelve targets, then all three folds. Averaging seed AUCs or pooling every fold is a different calculation.")
    st.caption("A required fold/target with only one class makes the all-twelve endpoint unestimable for that bootstrap draw. The D16 review retained 797 draws and recorded 203 invalid draws.")
    source("R2", "R3")


def math_precision():
    badge("A2 research proposal · not adopted", "gold")
    st.subheader("Keep support, attribution, and conflict separate")
    st.latex(r"W_t^+=\max_c p_{ct},\qquad G_t^+=\max_c p_{ct}r_{ct}a_{ct}(1-u_{ct})k_{ct}h_{ct}")
    st.latex(r"D_t^+=\max_c[p_{ct}-r_{ct}]_+a_{ct}(1-u_{ct})")
    st.write("W records raw candidate support; G requires attribution and eligibility; D records discordance. Each maximum is restricted to sources with the requisite axes known. An empty eligible set remains UNKNOWN, not zero.")
    st.write("A2 also proposed a joint polarity distribution J=(j₀₀,j₁₀,j₀₁,j₁₁), allowing positive and negative support to coexist without assuming their independence.")
    st.latex(r"\begin{aligned}P(U)&=1-r, &P(A)&=r(1-a),\\P(?)&=ra[u+(1-u)j_{00}],&P(+)&=ra(1-u)j_{10},\\P(-)&=ra(1-u)j_{01},&P(\pm)&=ra(1-u)j_{11}.\end{aligned}")
    a, b, c = st.columns(3)
    r = a.slider("Relevance r", 0.0, 1.0, 0.8, 0.05)
    assess = b.slider("Assessability a", 0.0, 1.0, 0.9, 0.05)
    u = c.slider("Ambiguity u", 0.0, 1.0, 0.2, 0.05)
    choice = st.selectbox("Illustrative joint polarity", ["Mostly positive", "Conflicting support", "Little definite support"])
    joint = {"Mostly positive": [0.1, 0.7, 0.1, 0.1], "Conflicting support": [0.1, 0.15, 0.15, 0.6], "Little definite support": [0.7, 0.1, 0.1, 0.1]}[choice]
    states = evidence_states(r, assess, u, joint)
    fig = go.Figure(go.Bar(x=["U", "A", "?", "+", "−", "±"], y=list(states.values()), marker_color=[BLUE, GOLD, "#a9a2dc", TEAL, "#9eb1c9", RED], text=[f"{v:.3f}" for v in states.values()], textposition="outside"))
    fig.update_yaxes(range=[0, 1], title="Illustrative state probability")
    chart(fig, 360)
    st.metric("Sum of six states", f"{sum(states.values()):.6f}")
    st.caption("U = unrelated; A = relevant but unassessable; ? = uncertain; + = positive; − = negative; ± = conflicting. The labels describe a proposed evidence ontology, not six diagnoses. These are separate from the twelve MRI target confidences.")
    takeaway("Normalization can be proved algebraically. Clinical semantics, calibration, and usefulness require their own evidence.")
    source("M4", "M5")


def mathematics():
    hero("The mathematics behind the decisions.", "Choose an equation, change an illustrative input, and see what the calculation preserves.", "RAVEN · MATHEMATICS")
    choice = st.selectbox("Mathematical exhibit", MATH_TOPICS, key="math_topic")
    [math_geometry, math_haar, math_interactions, math_learning, math_auc, math_precision][MATH_TOPICS.index(choice)]()
    note("For a short talk, use physical geometry, the Haar representation, and AUC. The interactions and A2 exhibits provide deeper mathematical material for questions. Explain the experiment status attached to each method before showing its result.")


@st.cache_data(show_spinner=False)
def phantom():
    return make_phantom()


def evidence():
    hero("Three dimensions. Three evidence states.", "A procedural phantom makes the source-learning idea visible.", "RAVEN · 3D EVIDENCE")
    badge("Illustrative synthetic volume", "gold")
    st.write("This volume is generated mathematically. It is not a patient scan, a segmented knee, or a RAVEN prediction.")
    volume, support = phantom()
    a, b, c = st.columns(3)
    orientation = a.selectbox("View plane", ["Axial", "Coronal", "Sagittal"])
    axis = {"Axial": 0, "Coronal": 1, "Sagittal": 2}[orientation]
    index = b.slider("Slice", 0, volume.shape[axis] - 1, volume.shape[axis] // 2)
    rate = c.slider("Illustrative withheld fraction", 0, 80, 40, 5, format="%d%%")
    hidden, visible = make_observation_masks(support, probability=rate / 100)
    plane, sup, hid = [image_at(x, orientation, index) for x in [volume, support, hidden]]
    a, b = st.columns(2)
    a.image(render_source_slice(plane, sup), caption="Observed synthetic source", width="stretch")
    b.image(render_masked_slice(plane, sup, hid), caption="Artificially withheld observations in orange", width="stretch")
    a, b, c = st.columns(3)
    a.metric("Visible observed positions", f"{visible.sum():,}")
    b.metric("Withheld observed positions", f"{hidden.sum():,}")
    c.metric("Outside defined support", f"{(~support).sum():,}")
    st.latex(r"T=O\cap M,\qquad V=O\setminus T,\qquad V\cap T=\varnothing,\qquad V\cup T=O")
    st.write("The support of this phantom is known by construction. In real MRI, a zero-valued pixel cannot simply be declared outside anatomy or outside observed support.")
    with st.expander("Rotate the synthetic three-dimensional object"):
        vol = volume[::4, ::4, ::4]
        zz, yy, xx = np.indices(vol.shape)
        fig = go.Figure(go.Isosurface(x=xx.ravel(), y=yy.ravel(), z=zz.ravel(), value=vol.ravel(),
            isomin=0.29, isomax=0.58, surface_count=3, opacity=0.35, colorscale="Teal", showscale=False,
            caps=dict(x_show=False, y_show=False, z_show=False)))
        fig.update_layout(scene=dict(xaxis_title="Illustrative x", yaxis_title="Illustrative y", zaxis_title="Illustrative z", aspectmode="data"))
        chart(fig, 460)
    source("M2", "M3", "S0")
    note("Move the slice, then change the withheld fraction. Orange means an observed value withheld for an experiment. Dark exterior means outside the phantom’s predefined source domain. Neither is a pathology label.")


def results():
    hero("Measured results, with their context.", "Competition scoring, developmental experiments, and technical execution answer different questions.", "RAVEN · RESULTS")
    tab = st.radio("Result family", ["Competition", "D16 matched comparison", "Earlier experiments", "Technical progress"], horizontal=True, key="result_family")
    if tab == "Competition":
        a, b = st.columns([1, 2])
        with a:
            st.metric("R5 public macro ROC-AUC", "0.549")
            badge("Owner-reported external result")
        with b:
            st.write("The October 30 score guide attributes this result to R5 submission 57511924, scored on October 22. The live Kaggle account was not queried for this presentation.")
            st.write("This is a ranking metric across twelve targets. It is not 54.9% classification accuracy. The recovered records do not supply a private score or a later independently labeled test AUC.")
        st.latex(r"\mathrm{Macro\ AUC}=\frac1{12}\sum_{t=1}^{12}\mathrm{AUC}_t")
        st.caption("The historical >0.9800 objective was an aspiration and was not achieved by the reported result.")
        source("R1")
    elif tab == "D16 matched comparison":
        d = STAGES["D16"]
        st.write("**Question:** did the source-reconstruction pretraining improve a fixed downstream readout?")
        st.write("Twelve frozen encoders, four treatments, three seeds, 48 mean/standard-deviation features, and fold-local ridge readouts with λ=1. The fresh encoder also received a fitted readout. The real-valued ridge outputs were evaluated as ranking scores; calibrated probabilities were not established.")
        labels = {"RANDOM_NO_PRETRAIN": "Fresh encoder", "SOURCE_HUBER": "Source Huber", "VISIBLE_SHUFFLE_HUBER": "Shuffled Huber", "SOURCE_MSE": "Source MSE"}
        vals = [PUBLIC["d16"]["seed_averaged"][k]["equal_fold_macro"] for k in labels]
        fig = go.Figure(go.Bar(x=list(labels.values()), y=vals, marker_color=[BLUE, TEAL, "#929fba", GOLD], text=[f"{v:.4f}" for v in vals], textposition="outside"))
        fig.add_hline(y=0.5, line_dash="dot", line_color="#9aa8ba")
        fig.update_yaxes(range=[0, 0.8], title="Equal-fold primary macro ROC-AUC")
        chart(fig, 380)
        st.caption("58 repeatedly exposed development studies; original 20/19/19 folds. These are not four Kaggle submissions or fresh independent tests.")
        a, b, c = st.columns(3)
        a.metric("Huber − fresh", f"{d['primary_delta']:+.6f}")
        b.metric("Bootstrap valid / planned", "797 / 1,000")
        c.metric("Target means up / down", "6 / 6")
        lo, hi = d["primary_ci_95"]
        st.write(f"The 95% paired fixed-prediction bootstrap interval was **[{lo:+.6f}, {hi:+.6f}]**. It crosses zero. No pretraining gain was established; no pretrained arm exceeded the fresh control on either reported endpoint.")
        st.caption("The bootstrap omits retraining variability. Patient independence was unknown. The 203 invalid draws had a one-class required target/fold; all twelve targets remained required.")
        st.subheader("Which targets changed?")
        fig = go.Figure(go.Bar(x=TARGETS["delta"], y=TARGETS["target"], orientation="h", marker_color=[TEAL if v >= 0 else RED for v in TARGETS["delta"]]))
        fig.update_layout(xaxis_title="Huber minus fresh · target AUC", yaxis=dict(autorange="reversed"))
        chart(fig, 460)
        with st.expander("Exact twelve-target results and label supports"):
            columns = ["target", "positive_studies", "negative_studies", "fresh_equal_fold_AUC", "pretrained_Huber_equal_fold_AUC", "delta"]
            st.dataframe(TARGETS[columns], hide_index=True, width="stretch")
            st.caption("Supports are across all 58 studies, not within each fold. Target improvements are descriptive and were not used to create a selected post-result hybrid.")
        source("R2", "R3", "R9")
    elif tab == "Earlier experiments":
        entries = [STAGES[k] for k in ["P19", "P21", "P23"]]
        titles = ["P19 · ranking loss", "P21 · input support", "P23 · fitted readout"]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=titles, y=[e["control_primary_macro_auc"] for e in entries], name="Paired control", marker_color=BLUE))
        fig.add_trace(go.Bar(x=titles, y=[e["candidate_primary_macro_auc"] for e in entries], name="Candidate", marker_color=TEAL))
        fig.update_layout(barmode="group", yaxis=dict(range=[0, 0.75], title="Equal-fold primary macro-AUC"))
        chart(fig, 400)
        st.caption("Separate paired historical experiments on exposed reference studies. These bars are not a sequential leaderboard trajectory.")
        for e, title in zip(entries, titles):
            with st.container(border=True):
                st.markdown(f"**{title}: {e['primary_delta']:+.6f}**")
                st.write(e["interpretation"] + ".")
        st.subheader("The P22 training-fit control")
        p22 = STAGES["P22"]
        a, b = st.columns(2)
        a.metric("Real-label TRAIN AUC", f"{p22['candidate_train_auc']:.4f}")
        b.metric("Shuffled-label TRAIN AUC", f"{p22['permuted_train_auc_mean']:.4f}")
        st.write("Both high training scores showed fitting capacity. The later P23 outer score was 0.5471, with an ACL regression and a paired interval crossing zero. The candidate was not adopted.")
        with st.expander("Paired uncertainty intervals"):
            for e, title in zip(entries, titles):
                st.write(f"{title}: {e['primary_ci_95']}; {e['primary_bootstrap_valid']} valid draws, {e['primary_bootstrap_invalid']} invalid.")
            st.caption("P19’s primary interval was a post-result supplement, not its original precommitted interval. All are conditional on stored predictions and are not retraining intervals.")
        source("R4", "R5", "R6", "R7")
    else:
        records = CONTENT["technical_results"]
        for item in records:
            with st.container(border=True):
                st.markdown(f"### {item['value']} · {item['title']}")
                st.write(item["meaning"])
                st.caption(item["limit"])
        source("R8", "M3", "O1", "O2", "A1")
    note("For the main talk, show the competition result and D16. A negative or mixed experiment is useful when its design cleanly tests the claim. Explain what changed, what stayed fixed, and what the result allowed you to conclude.")


def volume_analysis_page():
    render_volume_analysis(hero=hero, chart=chart, badge=badge, note=note)


def lessons():
    hero("What the experiments taught us.", "The scientific result includes the hypotheses the evidence did not support.", "RAVEN · LESSONS")
    for x in CONTENT["lessons"]:
        with st.container(border=True):
            st.markdown(f"### {x['title']}")
            st.write(x["finding"])
            takeaway(x["lesson"])
    source("D1", "M5", "M6", "R2", "R5", "R6", "R7")
    note("The 576/576 example belongs to synthetic report-evidence tests. Explain the exact overlap correction before quoting the perfect score. It is a methodological lesson, not an MRI result. Avoid turning technical completion counts into disease-detection claims.")


def frontier():
    hero("What remains open.", "An honest endpoint for the presentation and a precise starting point for future research.", "RAVEN · RESEARCH FRONTIER")
    a, b = st.columns(2)
    with a:
        st.subheader("Native mathematical models")
        st.write("The multiresolution interaction head was implemented and tested with synthetic inputs. A2 formalized support, attribution, uncertainty, and conflict. Their clinical benefit and adoption were not established by those tests.")
        st.subheader("Generalization")
        st.write("The developmental experiments reused a 58-study reference. Stronger independent evidence requires qualified labels and separation from previous fitting and model selection.")
    with b:
        st.subheader("The OAI investigation")
        st.write("The November records progressed from metadata access to twelve reconstructed pilot volumes and a descriptive 600-assessment endpoint census. The November 7 protocol still had unapproved clinical label rules and unresolved exact reader-series provenance.")
        st.subheader("What the recovered record supports")
        st.write("A technical reconstruction and endpoint-feasibility investigation, with no later independent diagnostic AUC recovered. The two inspected pilot knees were to be excluded from a future independent evaluation.")
    st.caption("The earlier shorthand that OAI already mapped nine targets is superseded by the more restrictive November 7 endpoint protocol.")
    with st.expander("Endpoint distinctions preserved in the protocol"):
        st.dataframe(pd.DataFrame(CONTENT["oai_endpoints"]), hide_index=True, width="stretch")
    takeaway("RAVEN’s next scientific claim must be earned by the corresponding evidence—not inferred from the completeness of its architecture.")
    source("M1", "M4", "O1", "O2", "R1")
    note("End with a research conclusion: the work established a source-aware mathematical framework, executed bounded experiments, and exposed specific limits. Future validation is a concrete research need, not a number to fill in for the presentation.")


def sources_page():
    hero("The record behind the presentation.", "Recovered from saved project files, archived conversations, and the earlier RAVEN and CIOS presentations.", "RAVEN · SOURCES")
    st.write(CONTENT["coverage_summary"])
    st.caption("Indexing a file establishes that it was located. It does not mean every version was independently audited. The curated records below support the presentation’s claims.")
    with st.expander("Suggested 12–15 minute presentation route", expanded=True):
        st.dataframe(pd.DataFrame(CONTENT["talk_route"]), hide_index=True, width="stretch")
    st.subheader("Project source register")
    rows = []
    for key, value in CONTENT["sources"].items():
        rows.append({"Ref": key, "Source": value["title"], "Date / role": value["date"], "Use": value["use"]})
    query = st.text_input("Search the source register", placeholder="geometry, D16, A2, OAI…")
    df = pd.DataFrame(rows)
    if query:
        df = df[df.apply(lambda row: query.casefold() in " ".join(map(str, row)).casefold(), axis=1)]
    st.dataframe(df, hide_index=True, width="stretch")
    st.subheader("Public technical references")
    st.markdown("- [DICOM PS3.3 — Image Plane Module](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html)\n- [Streamlit — mathematical display](https://docs.streamlit.io/develop/api-reference/text/st.latex)\n- [NiBabel — NIfTI images and coordinate transforms](https://nipy.org/nibabel/nifti_images.html)")
    st.subheader("Presentation downloads")
    a, b, c = st.columns(3)
    a.download_button("Aggregate results JSON", (ROOT / "data/verified_results.json").read_bytes(), "RAVEN_historical_results.json", "application/json")
    b.download_button("Twelve-target CSV", (ROOT / "data/d16_target_results.csv").read_bytes(), "RAVEN_D16_target_results.csv", "text/csv")
    c.download_button("Presenter notes", (ROOT / "docs/PRESENTER_NOTES.md").read_bytes(), "RAVEN_presenter_notes.md", "text/markdown")
    with st.expander("How the exhibits were prepared"):
        st.write("The layout follows the recovered CIOS public Streamlit package. Aggregate RAVEN results were recovered from its previous showcase and checked against the primary stage reports. Mathematical examples and the optional numerical volume lab are new reimplementations of documented operators, with known-answer and algebraic identity checks. They do not execute a trained RAVEN provider. No model was retrained and no new labeled MRI or leaderboard evaluation was performed while building this presentation.")


{
    "Mission Control": home, "The Research Story": story, "How RAVEN Works": architecture,
    "The Mathematics": mathematics, "3D Evidence": evidence, "Volume Analysis": volume_analysis_page, "Measured Results": results,
    "What We Learned": lessons, "Research Frontier": frontier, "Sources & Presentation": sources_page,
}[section]()

st.divider()
left, middle, right = st.columns([1, 3, 1])
left.button("← Previous", on_click=navigate, args=(-1,), disabled=PAGES.index(section) == 0, width="stretch")
middle.caption(f"RAVEN · {PAGES.index(section)+1} / {len(PAGES)} · {section}")
right.button("Next →", on_click=navigate, args=(1,), disabled=PAGES.index(section) == len(PAGES)-1, width="stretch")

