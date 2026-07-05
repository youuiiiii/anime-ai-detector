Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Push-Location $PSScriptRoot
try {
    streamlit run app.py
}
finally {
    Pop-Location
}
