#!/bin/bash
conda create -n $(cat CONDA_ENV) python=$(cat PYTHON_VERSION) -y