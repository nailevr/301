#!/bin/bash

# Setup script for FairFace training on Mac M4 Pro
echo "Setting up FairFace training environment..."

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv fairface_env
source fairface_env/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install PyTorch with MPS support
echo "Installing PyTorch with MPS support..."
pip install torch torchvision torchaudio

# Install other requirements
echo "Installing other requirements..."
pip install -r requirements.txt

# Create necessary directories
echo "Creating directories..."
mkdir -p uploads
mkdir -p models
mkdir -p results

# Download dataset (this will happen during training)
echo "Dataset will be downloaded during training..."

echo "Setup complete!"
echo "To activate the environment, run: source fairface_env/bin/activate"
echo "To start training, run: python train_model.py"
echo "To test inference, run: python inference.py"


