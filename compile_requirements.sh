#!/bin/bash

# Exit script on error
set -e

# Check if a Conda environment is activated
if [ -z "$CONDA_PREFIX" ]; then
  echo "Error: No Conda environment detected. Please activate a Conda environment before running this script."
  exit 1
fi

# Read expected Conda environment name from the file
EXPECTED_ENV=$(cat CONDA_ENV)

# Check if the active Conda environment matches the expected one
if [ $(basename "$CONDA_PREFIX") != "$EXPECTED_ENV" ]; then
  echo "Error: The active Conda environment does not match the expected environment ($EXPECTED_ENV)."
  echo "Current environment: $(basename "$CONDA_PREFIX")"
  echo "Expected environment: $EXPECTED_ENV"
  exit 1
fi

# Function to check exact Python version
check_exact_python_version() {
  required_version=$1
  python_version=$(python3 --version 2>&1 | awk '{print $2}')

  if [[ $python_version != $required_version* ]]; then
    echo "Error: Python $required_version.x is required. Current version is $python_version."
    exit 1
  fi
}

valid_devices="--cpu/--cu124"

# Check for the command-line argument
if [ "$#" -eq 0 ]; then
  echo "Error: Please provide an argument. Use $valid_devices"
  exit 1
elif [ "$#" -eq 1 ]; then
  PYTHON_VERSION=$(cat PYTHON_VERSION)
  if [ "$1" = "--cpu" ]; then
    device="cpu"
    check_exact_python_version $PYTHON_VERSION
  elif [ "$1" = "--cu124" ]; then
    device="cu124"
    check_exact_python_version $PYTHON_VERSION
  else
    echo "Error: Invalid argument. Use $valid_devices"
    exit 1
  fi
else
  echo "Error: Too many arguments. Use $valid_devices"
  exit 1
fi

os=$(uname -s | tr '[:upper:]' '[:lower:]')
arch=$(uname -m | tr '[:upper:]' '[:lower:]')

index_filepath="requirements/${os}/${arch}/${device}/all.in"
requirements_filepath="requirements/${os}/${arch}/${device}/all.txt"

# Check if the requirements directory structure exists
if [ ! -f "$index_filepath" ]; then
  echo "Error: Requirements index file not found at $index_filepath"
  exit 1
fi

# Check if pip-tools is installed, install it if not
if ! command -v pip-compile &> /dev/null; then
    echo "Installing pip-tools ..."
    pip install pip-tools
fi

echo "Requirements are gathered from $index_filepath"
echo "Compiled requirements file will be written to $requirements_filepath"

echo "Compilation has started ..."
pip-compile --rebuild --verbose --output-file $requirements_filepath $index_filepath
echo "... compilation is done"

echo ""
echo "✅ Requirements compilation completed!"
echo "📁 Compiled requirements saved to: $requirements_filepath"
echo ""
echo "To install with these requirements, run:"
echo "  bash install.sh --$device"