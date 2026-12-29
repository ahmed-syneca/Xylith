# Starts the backend with the project's own Python (.venv), which has Mirage and PaddleOCR installed.
# A plain "uvicorn main:app --reload" in a terminal without the .venv activated uses another Python and fails
# with "No module named 'cactus'".
Set-Location $PSScriptRoot
& "$PSScriptRoot\.venv\Scripts\python.exe" -m uvicorn main:app --reload
