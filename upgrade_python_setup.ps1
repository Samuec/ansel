# Script to recreate virtual environment with Python 3.9+ and install u-Segment3D
# Run this AFTER installing Python 3.9+ from python.org

Write-Host "Checking available Python versions..." -ForegroundColor Cyan
py --list

Write-Host "`nPlease select a Python version (3.9, 3.10, 3.11, or 3.12)" -ForegroundColor Yellow
Write-Host "NOTE: u-Segment3D requires Python 3.9-3.12 (NOT 3.13 or 3.14)" -ForegroundColor Red
$pythonVersion = Read-Host "Enter Python version (e.g., 3.12)"

# Validate version
$validVersions = @("3.9", "3.10", "3.11", "3.12")
if ($pythonVersion -notin $validVersions) {
    Write-Host "ERROR: Python $pythonVersion is not supported. u-Segment3D requires Python 3.9-3.12" -ForegroundColor Red
    Write-Host "Please install Python 3.12 from https://www.python.org/downloads/" -ForegroundColor Yellow
    exit 1
}

# Navigate to project directory
Set-Location $PSScriptRoot

Write-Host "`nRemoving old virtual environment..." -ForegroundColor Cyan
if (Test-Path "venv") {
    Remove-Item -Recurse -Force venv
}

Write-Host "Creating new virtual environment with Python $pythonVersion..." -ForegroundColor Cyan
py -$pythonVersion -m venv venv

Write-Host "Activating virtual environment..." -ForegroundColor Cyan
& .\venv\Scripts\Activate.ps1

Write-Host "Upgrading pip..." -ForegroundColor Cyan
python -m pip install --upgrade pip

Write-Host "Installing u-Segment3D from cloned repository..." -ForegroundColor Cyan
pip install ..\u-segment3D

Write-Host "`nInstalling other dependencies..." -ForegroundColor Cyan
Write-Host "You may need to reinstall: cellpose, numpy, pandas, scikit-image, matplotlib, tifffile, etc." -ForegroundColor Yellow
Write-Host "Run: pip install cellpose numpy pandas scikit-image matplotlib tifffile tqdm yaml" -ForegroundColor Yellow

Write-Host "`nVerifying u-Segment3D installation..." -ForegroundColor Cyan
python -c "import segment3D; print('u-Segment3D installed successfully!')" 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host "SUCCESS: u-Segment3D is installed!" -ForegroundColor Green
} else {
    Write-Host "ERROR: u-Segment3D installation verification failed" -ForegroundColor Red
}

Write-Host "`nDone! Your virtual environment is ready." -ForegroundColor Green

