$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    if (-not (Test-Path ".venv\Scripts\python.exe")) {
        py -3.13 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw "Python 3.13 is required. See README.md." }
    }
    & ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation did not complete." }
    & ".\.venv\Scripts\python.exe" -m streamlit run app.py
    if ($LASTEXITCODE -ne 0) { throw "Streamlit exited with an error." }
}
finally {
    Pop-Location
}
