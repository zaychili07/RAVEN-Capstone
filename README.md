# RAVEN — See Beyond the Slice

An interactive mathematics-capstone presentation for **Isaiah Washington**, using the style and navigation of the recovered CIOS Streamlit presentation.

## Run locally on Windows

Use Python 3.13, which is the version used for the working Windows installation. Extract the ZIP into a new folder, open PowerShell in that folder, and run:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The terminal displays the local browser address. Keep that terminal open during your presentation. No GPU, RAVEN checkpoint, or MRI dataset is required for this presentation.

On later runs:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## macOS / Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

## Presentation chapters

1. Mission Control
2. The Research Story
3. How RAVEN Works
4. The Mathematics — six interactive exhibits
5. 3D Evidence — synthetic observed/withheld/support illustration
6. Volume Analysis — live numerical analysis of a demonstration or supplied 3D image
7. Measured Results — competition, D16, earlier experiments, technical progress
8. What We Learned
9. Research Frontier
10. Sources & Presentation

Use the sidebar or Previous/Next buttons. Enable **Show presenter notes** for speaking prompts. A 12–15 minute route and fuller script are included in `docs/PRESENTER_NOTES.md`.

## What is calculated live

Six mathematical illustrations cover physical coordinates, orthonormal transforms, pair-interaction identities, loss curves, pairwise AUC, and a proposed evidence-state map. They are educational reimplementations of documented equations.

The **Volume Analysis** page also calculates actual statistics and representation diagnostics for an input volume: voxel counts, mean and population standard deviation, intensity percentiles, a histogram, physical lengths when spacing is established, array-axis slices, fractional 4 × 4 × 4 pooling, and Haar component energies. It can export a JSON report of the calculation. The built-in phantom makes this page usable immediately.

Supported optional inputs are a single **3D .nii/.nii.gz** NIfTI volume, **.npy**, or an explicitly selected array from **.npz**. NIfTI uses its selected affine and declared spatial units. NumPy files need explicitly supplied axis spacings for millimetre measurements; otherwise calculations retain voxel/index units. Four-dimensional inputs, nonfinite values and nonnumeric arrays are rejected. Array-axis slices are not anatomical reslices, and raw DICOM study folders are not supported by this presentation's numerical lab.

This public-deployment copy limits uploaded files to **32 MB**, decoded arrays to **64 MiB**, and arrays to **16,000,000 voxels**. The original local presentation package remains unchanged, with its 128 MB upload setting and larger library defaults. Limits are enforced when listing an uploaded NPZ, loading the selected array, and calculating its numerical report; the built-in demonstration is unchanged.

Slice previews contain at most **512 pixels per in-plane axis**. Larger planes are explicitly labeled as downsampled previews using regular original-index strides, without interpolation. Plot coordinates retain those original indices. The full accepted volume still supplies the exact statistics, percentiles, histogram, fractional pooling, Haar calculation and JSON report.

Uploads are processed by the machine running Streamlit. Run locally to keep the numerical analysis on your own computer. Uploaded arrays remain in the current app session; no shared data cache or raw-file saving is used. The exported report omits the source filename and free-text header fields but retains numerical geometry and intensity summaries.

The results page loads historical aggregate evidence. The synthetic volume comes from the previous RAVEN presentation and is explicitly labeled. No patient MRI, report text, identifiers, source feature arrays, or trained checkpoint is needed to present the project. The lab does **not** execute a trained RAVEN provider, produce its twelve abnormality scores, or create new clinical performance evidence.

## Source basis

The project source register is in `data/presentation.json`; exact aggregate values are in `data/verified_results.json` and `data/d16_target_results.csv`. The presentation was reconstructed from the accessible saved RAVEN record, including prior conversation exports, current source documents, experiment reviews, and the previous RAVEN and CIOS presentation packages.

The archive search indexed 2,408 RAVEN file records, including repeated versions. Thirteen archived PDFs produced twelve unique byte contents, 122 pages, and 226,171 extracted characters. Selected primary records were read and reconciled; this is not a claim that all file versions or every past chat were audited.

## Public deployment

The app is publicly available at [raven-research-demo.streamlit.app](https://raven-research-demo.streamlit.app/). Its source is [zaychili07/RAVEN-Capstone](https://github.com/zaychili07/RAVEN-Capstone), branch **main**, with **app.py** as the entrypoint and **Python 3.13** configured on Streamlit Community Cloud. The separate private archive-extraction bundle is not part of the public repository.

See the official guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app

Public visibility and live operation were verified on **December 10, 2026 (America/New_York)**. See `DEPLOYMENT.md` and `docs/VERIFICATION.md` for the observed check scope. Historical RAVEN publication and validation decisions remain part of the project record.

## Verification

The mathematical examples have unit tests for identities and edge cases. The app also has a presentation smoke check that exercises its chapters and mathematical exhibits. See `docs/VERIFICATION.md` for the actual checks performed on this delivery.

```bash
python -m unittest discover -s tests -v
```

