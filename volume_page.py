"""Live numerical volume analysis for the RAVEN capstone presentation.

The lab applies documented mathematical operators to a supplied array. It does
not call a trained RAVEN provider or produce diagnostic target predictions.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from illustrations import haar_reconstruct
from synthetic_phantom import make_phantom
from volume_analysis import analyze_volume, list_npz_keys, load_volume, slice_preview


PUBLIC_MAX_DECODED_BYTES = 64 * 1024 * 1024
PUBLIC_MAX_VOXELS = 16_000_000
PREVIEW_MAX_PER_AXIS = 512
PUBLIC_INPUT_LIMITS = {
    "max_bytes": PUBLIC_MAX_DECODED_BYTES,
    "max_voxels": PUBLIC_MAX_VOXELS,
}


def render_volume_analysis(*, hero, chart, badge, note):
    hero("Run the mathematics on a volume.",
         "Inspect the array, measure its geometry and intensity distribution, then examine its spatial representation.",
         "RAVEN · VOLUME ANALYSIS")
    st.write("This page performs numerical analysis on a 3D image. The historical RAVEN model and its twelve abnormality predictions are separate from these calculations.")
    mode = st.radio("Analysis input", ["Built-in demonstration", "Analyze a volume"],
                    horizontal=True, key="volume_input_mode")
    if mode == "Built-in demonstration":
        badge("Synthetic demonstration · calculated live", "gold")
        st.caption("The procedural phantom has no measured physical spacing. Its axes are array indices. All array cells, including zeros, participate in these statistics.")
        volume = make_phantom()[0]
        report = analyze_volume(volume)
        label = "Built-in synthetic phantom"
    else:
        st.caption("Accepts a single 3D NIfTI (.nii or .nii.gz), NumPy array (.npy), or selected array from .npz. Uploads are processed wherever this app runs; run it on your own computer for local analysis.")
        st.caption("Public-app limits: 32 MB uploaded file, 64 MiB decoded array, and 16 million voxels.")
        uploaded = st.file_uploader("Choose a volume", type=["nii", "gz", "npy", "npz"], key="volume_file")
        data, selected_key, spacing = None, None, None
        valid_input = uploaded is not None
        if uploaded is not None:
            data = uploaded.getvalue()
            is_numpy = uploaded.name.lower().endswith((".npy", ".npz"))
            if uploaded.name.lower().endswith(".npz"):
                try:
                    keys = list_npz_keys(data, **PUBLIC_INPUT_LIMITS)
                    selected_key = st.selectbox("Array to analyze", keys, index=None,
                                                placeholder="Select the volume array", key="npz_volume_key")
                    valid_input = selected_key is not None
                except ValueError as exc:
                    st.error(str(exc))
                    valid_input = False
            if is_numpy:
                use_spacing = st.checkbox("I can supply the spacing for each array axis in millimetres", key="volume_spacing_known")
                if use_spacing:
                    columns = st.columns(3)
                    spacing = tuple(columns[i].number_input(f"Axis {i} spacing (mm)", min_value=0.001,
                                   value=1.0, step=0.1, format="%.3f", key=f"volume_spacing_{i}") for i in range(3))
                    st.caption("These values are your explicit geometry assumptions. Match their order to the array axes.")
                else:
                    st.caption("Without supplied spacing, measurements remain in voxel/index units.")
            else:
                st.caption("NIfTI geometry uses the selected file affine and its declared spatial units. The image is not reoriented or registered.")
        run_col, clear_col = st.columns([1, 1])
        if run_col.button("Run volume analysis", type="primary", disabled=not valid_input, key="run_volume"):
            try:
                with st.spinner("Calculating volume statistics and the spatial representation…"):
                    loaded = load_volume(data, uploaded.name, spacing=spacing,
                                         npz_key=selected_key, **PUBLIC_INPUT_LIMITS)
                    computed = analyze_volume(loaded, **PUBLIC_INPUT_LIMITS)
                st.session_state["active_volume_analysis"] = (loaded.array, computed, uploaded.name)
            except (ValueError, OSError, ImportError) as exc:
                st.error(f"The volume could not be analyzed: {exc}")
        if clear_col.button("Clear uploaded analysis", key="clear_volume"):
            st.session_state.pop("active_volume_analysis", None)
        active = st.session_state.get("active_volume_analysis")
        if active is None:
            st.info("Choose a volume and run the analysis. You can use the built-in demonstration immediately.")
            return
        volume, report, label = active
        badge("Uploaded volume · numerical analysis")
        st.write(f"**Active analysis:** {label}")
        st.caption("Changing the selected file or its spacing takes effect after Run volume analysis. Uploaded arrays are kept in this app session, without a shared analysis cache.")

    st.subheader("1 · What was actually measured?")
    a, b, c, d = st.columns(4)
    a.metric("Array shape", " × ".join(map(str, report["shape"])))
    b.metric("Voxels", f"{report['n_voxels']:,}")
    c.metric("Mean intensity", f"{report['mean']:.5g}")
    d.metric("Population SD", f"{report['std']:.5g}")
    st.caption(f"Input dtype: {report['dtype']}. Finite values: {100 * report['finite_fraction']:.1f}%. Nonfinite inputs are rejected instead of silently imputed. Zero intensity is included as an observed numeric value.")
    st.latex(r"\mu=\frac{1}{N}\sum_{i=1}^{N}x_i,\qquad \sigma=\sqrt{\frac{1}{N}\sum_{i=1}^{N}(x_i-\mu)^2}")
    spacing_mm = report["spacing_mm"]
    if spacing_mm is not None:
        rows = [{"Array axis": i, "Samples": report["shape"][i], "Spacing (mm)": spacing_mm[i],
                 "Cell-support length (mm)": report["axis_support_lengths_mm"][i],
                 "First-to-last centre span (mm)": report["axis_center_spans_mm"][i]} for i in range(3)]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.latex(r"L_a=n_a\Delta_a,\qquad C_a=(n_a-1)\Delta_a")
        st.caption("Lengths follow the image's own array-axis vectors; they are not anatomical knee dimensions or world-axis bounding-box lengths. The cell-support length differs from the span between outermost voxel centres.")
    else:
        st.info("Physical spacing is not established for this input. No millimetre measurement is inferred.")
    for message in report.get("notes", []):
        st.caption(message)
    if report.get("affine_mm") is not None:
        with st.expander("Inspect the file's coordinate transform"):
            st.latex(r"[x,y,z,1]^\top=A[i,j,k,1]^\top")
            st.dataframe(pd.DataFrame(report["affine_mm"]), hide_index=True, width="stretch")
            st.caption("The selected NIfTI affine, converted to millimetres. These coordinates do not independently establish anatomical registration or scan quality.")

    st.subheader("2 · Inspect a slice and its intensity distribution")
    a, b = st.columns(2)
    axis = a.selectbox("Array axis normal to the slice", [0, 1, 2], key="volume_slice_axis")
    axis_size = volume.shape[axis]
    if axis_size > 1:
        index = b.slider("Slice index", 0, axis_size - 1, axis_size // 2,
                         key=f"volume_slice_index_{axis}_{axis_size}")
    else:
        index = 0
        b.caption("This axis contains one slice.")
    plane, preview_strides = slice_preview(volume, axis, index,
                                           max_per_axis=PREVIEW_MAX_PER_AXIS)
    original_plane_shape = tuple(volume.shape[a] for a in range(3) if a != axis)
    row_indices = np.arange(plane.shape[0]) * preview_strides[0]
    column_indices = np.arange(plane.shape[1]) * preview_strides[1]
    q = report["percentiles"]
    lo, hi = q["p1"], q["p99"]
    if lo == hi:
        lo, hi = report["min"], report["max"]
    if lo == hi:
        hi = lo + 1.0
    fig = go.Figure(go.Heatmap(z=plane, x=column_indices, y=row_indices,
                               colorscale="Gray", zmin=lo, zmax=hi,
                               colorbar=dict(title="Intensity")))
    fig.update_layout(xaxis_title="In-plane array column", yaxis_title="In-plane array row")
    fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1)
    chart(fig, 480)
    if preview_strides != (1, 1):
        st.caption(
            f"Display-only downsampled preview: {original_plane_shape[0]:,} × {original_plane_shape[1]:,} "
            f"to {plane.shape[0]} × {plane.shape[1]} pixels, using row/column index strides "
            f"{preview_strides[0]} / {preview_strides[1]} without interpolation. "
            "Each preview axis is at most 512 pixels. Statistics, histogram and spatial pooling "
            "still use the original full volume."
        )
    st.caption("The display window uses the volume's 1st–99th percentiles; the stored values and calculations are unchanged. Plot axes show original array indices. Physical anisotropy is not corrected, and an oblique volume is not resliced into anatomical planes here.")
    hist, edges = np.histogram(volume, bins=64)
    fig = go.Figure(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=hist,
                           width=np.diff(edges), marker_color="#8bbcff"))
    fig.update_layout(xaxis_title="Stored / scaled input intensity", yaxis_title="Voxel count")
    chart(fig, 300)
    st.caption("Histogram counts include the full array and all zero values. Intensities alone do not identify anatomy, pathology, or missing source support.")

    st.subheader("3 · What survives spatial pooling?")
    st.latex(r"h_{abc}=\sum_{ijk}W^{(0)}_{ai}W^{(1)}_{bj}W^{(2)}_{ck}x_{ijk},\qquad u=Bh")
    st.write("Equal-volume fractional pooling reduces the array to a 4 × 4 × 4 lattice. The Haar transform then separates the lattice into global, coarse-detail and finer-detail components. This applies the documented operator directly to intensities for demonstration; the archived proposed readout applied it to learned features.")
    cube = np.asarray(report["pooled_cube"])
    coeff = np.asarray(report["haar_coefficients"])
    level = st.selectbox("Components retained", ["Global only", "Global + coarse", "All components"], key="volume_projection")
    reconstruction = haar_reconstruct(coeff, {"Global only": "global", "Global + coarse": "coarse", "All components": "full"}[level])
    slice_id = st.slider("Pooled lattice slice", 0, 3, 1, key="volume_pool_slice")
    a, b = st.columns(2)
    cmin, cmax = float(cube.min()), float(cube.max())
    for column, matrix, title in [(a, cube, "Pooled data"), (b, reconstruction, level)]:
        with column:
            fig = go.Figure(go.Heatmap(z=matrix[slice_id], colorscale="Viridis", zmin=cmin,
                                       zmax=cmax if cmax > cmin else cmin + 1, showscale=False))
            fig.update_layout(title=title)
            chart(fig, 290)
    energy = report["haar_energy"]
    a, b, c = st.columns(3)
    a.metric("Global coefficient energy", f"{energy['global']:.5g}")
    b.metric("Seven coarse-detail energies", f"{energy['coarse_detail']:.5g}")
    c.metric("56 finer-detail energies", f"{energy['fine_detail']:.5g}")
    st.latex(r"\|h\|_2^2=u_0^2+\sum_{j\in C}u_j^2+\sum_{j\in F}u_j^2")
    st.caption("Energy preservation is an identity on the pooled lattice. Raw energies change with intensity scale; normalized energy fractions can change with an intensity offset. These values are representation diagnostics, not abnormality probabilities or clinical performance metrics.")
    export = dict(report)
    export["analysis_kind"] = "numerical_volume_characterization"
    export["input_kind"] = "synthetic" if mode == "Built-in demonstration" else "user_supplied"
    export["trained_raven_provider_executed"] = False
    export["source_filename_exported"] = False
    st.download_button("Download this numerical analysis", json.dumps(export, indent=2, allow_nan=False),
                       "RAVEN_volume_mathematics.json", "application/json", key="volume_report_download")
    note("State whether the selected image is synthetic or supplied. Explain the geometry assumptions before comparing millimetres. Then show what the global projection loses and how the exact inverse recovers the pooled lattice. These are live mathematical calculations, not a new RAVEN model evaluation.")
