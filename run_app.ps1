Set-Location -Path $PSScriptRoot
if (-not (Test-Path ".\artifacts\sentiment_pipeline.joblib")) {
    py .\triage_app.py --no-open
}
py -m streamlit run .\app.py --server.headless false