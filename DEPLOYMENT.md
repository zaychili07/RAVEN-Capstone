# RAVEN on Streamlit Community Cloud

## Repository contents

Use this deployment folder as the repository root. It includes the complete app and its aggregate presentation data. The separate archive-extraction bundle is not part of this application.

## Deployment settings

- Repository: https://github.com/zaychili07/RAVEN-Capstone
- Public app: https://raven-research-demo.streamlit.app/
- Initial application commit: `5eaefdc8eeee084f5fafa9e395c888e35f1d6c01`.
- Branch: main.
- Entrypoint: app.py.
- Python version: 3.13, selected in Advanced settings.
- Secrets: none required by this application.
- Host: https://share.streamlit.io/

Deployment and public visibility were verified on **December 10, 2026 (America/New_York)**. Streamlit's installation/startup reported **Python 3.13.18**, and its Share settings had **Public** checked. The homepage, rendered mathematics, results and built-in Volume Analysis were inspected successfully. Detailed observations and the browser's WebGL limitation are recorded in `docs/VERIFICATION.md`.

## Public-service changes

The presentation content is preserved. Uploaded files are limited to 32 MB, decoded arrays to 64 MiB and 16 million voxels. Displayed slice previews have at most 512 pixels per axis, with explicit sampling captions. Full-volume numerical calculations use the original accepted array. The built-in demonstration remains available immediately.

All 17 application and numerical tests passed in the available Python 3.12 test environment. Python 3.13 is the deployment target and the user's working Windows version.

Official guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
