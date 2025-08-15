#!/bin/bash

# Video MeanFlow Pipeline Environment Setup Script

echo "🚀 Setting up Video MeanFlow Pipeline environment..."

# Check Python version
python_version=$(python3 --version 2>&1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+')
required_version="3.8.0"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" = "$required_version" ]; then
    echo "✓ Python $python_version detected (>= 3.8 required)"
else
    echo "❌ Python 3.8+ required. Current version: $python_version"
    exit 1
fi

# Create virtual environment
echo "📦 Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip

# Ask user for device preference
echo ""
echo "Select installation type:"
echo "1) CPU only"
echo "2) CUDA 12.4"
echo ""
read -p "Enter your choice (1 or 2): " choice

case $choice in
    1)
        device="cpu"
        echo "📥 Installing Video MeanFlow Pipeline with CPU support..."
        ;;
    2)
        device="cu124"
        echo "📥 Installing Video MeanFlow Pipeline with CUDA 12.4 support..."
        ;;
    *)
        echo "❌ Invalid choice. Defaulting to CPU installation..."
        device="cpu"
        ;;
esac

# Install the package
bash install.sh --$device

echo ""
echo "🎉 Setup complete!"
echo ""
echo "To activate the environment in the future, run:"
echo "  source venv/bin/activate"
echo ""
echo "To install optional dependencies:"
echo "  pip install -e .[optional]  # For enhanced features"
echo "  pip install -e .[dev]       # For development"
echo "  pip install -e .[all]       # For everything"
echo ""
echo "To test the installation:"
echo "  python tests/test_video_pipeline.py" 