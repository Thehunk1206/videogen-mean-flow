#!/bin/bash

valid_devices="--cpu/--cu124"

# Check for the command-line argument
if [ "$#" -eq 0 ]; then
  echo "Error: Please provide an argument. Use $valid_devices"
  exit 1
elif [ "$#" -eq 1 ]; then
  if [ "$1" = "--cu124" ]; then
    echo "Installing Video MeanFlow Pipeline with CUDA 12.4 support..."
    pip install -e .[cu124] --extra-index-url https://download.pytorch.org/whl/cu124
  elif [ "$1" = "--cpu" ]; then
    echo "Installing Video MeanFlow Pipeline with CPU support..."
    pip install -e .[cpu] --extra-index-url https://download.pytorch.org/whl/cpu
  else
    echo "Error: Invalid argument. Use $valid_devices"
    exit 1
  fi
else
  echo "Error: Too many arguments. Use $valid_devices"
  exit 1
fi

echo "Installation completed successfully!"
echo ""
echo "To verify the installation, run:"
echo "  python tests/test_video_pipeline.py"
echo ""
echo "To install additional optional dependencies:"
echo "  pip install -e .[optional]" 