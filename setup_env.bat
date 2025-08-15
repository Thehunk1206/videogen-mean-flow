@echo off

REM Video MeanFlow Pipeline Environment Setup Script for Windows

echo 🚀 Setting up Video MeanFlow Pipeline environment...

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python not found. Please install Python 3.8+ and add it to PATH.
    pause
    exit /b 1
)

echo ✓ Python detected

REM Create virtual environment
echo 📦 Creating virtual environment...
python -m venv venv

REM Activate virtual environment
echo 🔧 Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo ⬆️  Upgrading pip...
python -m pip install --upgrade pip

REM Ask user for device preference
echo.
echo Select installation type:
echo 1) CPU only
echo 2) CUDA 12.4
echo.
set /p choice=Enter your choice (1 or 2): 

if "%choice%"=="1" (
    set device=cpu
    echo 📥 Installing Video MeanFlow Pipeline with CPU support...
    pip install -e .[cpu] --extra-index-url https://download.pytorch.org/whl/cpu
) else if "%choice%"=="2" (
    set device=cu124
    echo 📥 Installing Video MeanFlow Pipeline with CUDA 12.4 support...
    pip install -e .[cu124] --extra-index-url https://download.pytorch.org/whl/cu124
) else (
    echo ❌ Invalid choice. Defaulting to CPU installation...
    set device=cpu
    pip install -e .[cpu] --extra-index-url https://download.pytorch.org/whl/cpu
)

echo.
echo 🎉 Setup complete!
echo.
echo To activate the environment in the future, run:
echo   venv\Scripts\activate.bat
echo.
echo To install optional dependencies:
echo   pip install -e .[optional]  # For enhanced features
echo   pip install -e .[dev]       # For development  
echo   pip install -e .[all]       # For everything
echo.
echo To test the installation:
echo   python tests\test_video_pipeline.py
echo.
pause 