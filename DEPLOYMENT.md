# Publish RAVEN on Streamlit Community Cloud

## Repository contents

Use this deployment folder as the repository root. It includes the complete app and its aggregate presentation data. The separate archive-extraction bundle is not part of this application.

## Deployment settings

- Proposed repository name: RAVEN-Capstone (the repository has not yet been created).
- Branch: main.
- Entrypoint: app.py.
- Python version: 3.13, selected in Advanced settings.
- Secrets: none required by this application.
- Host: https://share.streamlit.io/

After the source is in GitHub, choose Create app, select the repository, branch and entrypoint, set Python 3.13, then deploy. A live URL exists only after Streamlit confirms successful deployment.

## Public-service changes

The presentation content is preserved. Uploaded files are limited to 32 MB, decoded arrays to 64 MiB and 16 million voxels. Displayed slice previews have at most 512 pixels per axis, with explicit sampling captions. Full-volume numerical calculations use the original accepted array. The built-in demonstration remains available immediately.

All 17 application and numerical tests passed in the available Python 3.12 test environment. Python 3.13 is the deployment target and the user's working Windows version.

Official guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
