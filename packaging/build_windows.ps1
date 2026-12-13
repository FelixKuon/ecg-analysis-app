# Baut "dist\ECG Breathing App\ECG Breathing App.exe" und eine ZIP zum Weitergeben (Windows, PowerShell).
# Voraussetzung: .venv mit  .venv\Scripts\pip install -e ".[gui,build]"
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
& .\.venv\Scripts\python.exe packaging\build.py @args
exit $LASTEXITCODE
