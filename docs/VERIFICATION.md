# Verification of this presentation

Prepared December 10, 2026, for Isaiah Washington's mathematics capstone.

## Application and mathematical checks

The application was exercised with Streamlit's AppTest in Python 3.12. The functional check visited all **ten chapters**, all **six mathematical exhibits**, and all **four result families**. It checked Previous/Next navigation, presenter notes, volume projections, all three array-axis slice views, and clearing an uploaded analysis.

The live-volume UI was checked with a real in-memory NPY load and its calculated report. AppTest has no file-uploader driver, so the resulting loaded volume was injected into the session for that part of the UI test. The decoding functions themselves were tested separately with NPY, NPZ, NIfTI, and compressed NIfTI bytes.

The original presentation checks covered **16 test methods**: eight illustration tests, one multi-page application test, and seven volume-analysis tests. The first complete suite passed all 15 then-existing methods; the seven-method volume suite passed after adding an overflow edge case and associated guards. The public-deployment copy adds one focused slice-preview test. Its complete **17-method suite passed in one run** in Python 3.12 (3.505 seconds), including all original checks and the bounded-preview test. Python 3.13 is the deployment target and the user's working Windows version; this additional automated run used the available Python 3.12 environment. The tests cover:

- Fractional pooling conservation, including odd axis sizes.
- Haar inversion, energy preservation, global mean and coarse block means.
- Direct versus factorized pair interactions and exact score allocation.
- AUC ties and undefined one-class inputs.
- Huber values and the six-state probability normalization.
- An independently calculated analytic 3D volume and anisotropic geometry.
- Explicit NPZ array selection, malformed files, size limits, and rejection of object, complex, nonfinite and four-dimensional data.
- Display-only slice previews bounded to 512 pixels per axis, exact original-index strides on all three slice axes, unchanged small planes, and a view rather than a full-plane copy.
- NIfTI unit conversion, unknown units, gzip input and a sheared affine's determinant-based voxel volume.
- Finite inputs whose derived statistics or geometry exceed float64 range.

All checks passed. No model checkpoint, GPU training, diagnostic inference or new historical-score computation was used in these tests.

## Equation rendering

All **27 displayed-equation strings** in the application were rendered with KaTeX 0.16.47 using strict parsing and `throwOnError`. There were **zero parse errors**. Equations are passed to Streamlit's mathematical display component, not a code block.

The separate research reference also passed its structural and mathematical check: 33 display equations and 38 inline expressions rendered, all headings and tables retained, all original links preserved, and all internal contents anchors resolved. Its mathematical fonts and styles are embedded for offline reading.

## Historical evidence checks

The D16 aggregate numbers and all twelve target results were compared with the recovered primary records. The target labels, supports and values match. The presentation preserves the distinction between the public R5 score, exposed-reference development comparisons, source-learning updates, technical reconstruction counts and proposed methods. It does not combine these into one accuracy trajectory.

The reference and application distinguish the implemented synthetic readout from an adopted MRI-trained model, A2 proposals from trained capability, and OAI reconstruction/metadata work from independent diagnostic validation. The archive inventory is a metadata index, not an assertion that every version was read.

## Practical limits of this verification

Checks ran in Linux with Python 3.12, Streamlit 1.68.0, Plotly 7.2.0, NumPy 2.3.5, pandas 2.2.3 and NiBabel 5.4.2. Requirements pin those tested package versions. Windows launch instructions target Python 3.13, which the user reports is working locally. This automated verification used Linux with Python 3.12; no Windows test run was performed here.

During local verification, a browser screenshot review could not be completed: the available Chromium wrapper had no browser binary, and the environment blocked the browser download with HTTP 403. AppTest verifies Python execution and widget behavior; it does not certify pixel-perfect browser layout. KaTeX parsing verifies mathematical rendering syntax, not final screen appearance. The later hosted-browser checks are recorded below.

The local verification described above was completed before public deployment. Current deployment details are recorded in `DEPLOYMENT.md`. The live analysis page can inspect a supplied 3D volume, but it does not execute the trained RAVEN provider or generate its twelve abnormality predictions.

## Hosted deployment check — December 10, 2026

The public app at https://raven-capstone.streamlit.app/ was inspected on **December 10, 2026 (America/New_York)**. The source repository is https://github.com/zaychili07/RAVEN-Capstone; the initial application commit was `5eaefdc8eeee084f5fafa9e395c888e35f1d6c01`.

- Streamlit installation/startup reported **Python 3.13.18**. The Share settings had **Public** checked.
- The homepage, rendered mathematical equations, owner-reported **0.549** competition result and D16 bar chart were viewed.
- Built-in Volume Analysis completed and displayed **702,464 voxels**, mean **0.099453**, and population standard deviation **0.17376**, along with its histogram, spatial pooling and Haar results. These are the displayed values for the synthetic demonstration.
- Changing the selected slice from **28 to 29** succeeded. Two-dimensional charts were viewed.
- The inspection browser did not support WebGL, so three-dimensional rendering was not verified there. This is a limitation of that browser check.

This hosted check verifies the observed startup, pages and interactions. It is not a rerun of the 17-method automated suite under Python 3.13. No user or patient scans were uploaded, and no trained RAVEN inference or new model-performance evaluation was performed.

## URL change — December 11, 2026

The public app address changed to https://raven-research-demo.streamlit.app/, and its rendered homepage was verified at that address on **December 11, 2026 (America/New_York)**. The December 10 record above retains the address used at that time.

## Reproduce the checks

From the extracted application folder, after installing requirements:

```bash
python -m unittest discover -s tests -v
```
