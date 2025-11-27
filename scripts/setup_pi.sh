#!/bin/bash
# Setup script for Raspberry Pi deployment

set -e

echo "=================================="
echo "  Edge Chatbot - Pi Setup"
echo "=================================="

# Update system
echo "Updating system packages..."
sudo apt update && sudo apt upgrade -y

# Install Python dependencies
echo "Installing Python 3 and pip..."
sudo apt install -y python3 python3-pip python3-venv

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Install PyTorch for Raspberry Pi (64-bit only)
echo "Installing PyTorch (this may take a while)..."
pip install --upgrade pip

ARCH=$(uname -m)
if [[ "$ARCH" != "aarch64" ]]; then
	echo "\n[!] Detected architecture: $ARCH"
	echo "    This setup expects Raspberry Pi OS 64-bit (aarch64)."
	echo "    PyTorch wheels are not officially published for 32-bit ARM."
	echo "    Please upgrade to a 64-bit OS or install PyTorch manually."
	exit 1
fi

# Use CPU wheels published for Linux/aarch64
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu

# Install other dependencies
echo "Installing project dependencies..."
pip install -r requirements-pi.txt

# Create necessary directories
mkdir -p logs
mkdir -p models

# Download default model
echo "Downloading default model (distilgpt2)..."
python scripts/download_model.py --model distilgpt2

# Set permissions
chmod +x src/main.py
chmod +x scripts/*.py

echo ""
echo "=================================="
echo "  Setup Complete!"
echo "=================================="
echo ""
echo "To run the chatbot:"
echo "  source venv/bin/activate"
echo "  python src/main.py --interface cli"
echo ""
echo "For web interface:"
echo "  python src/main.py --interface web --port 5000"
echo "  Then visit http://$(hostname -I | cut -d' ' -f1):5000"
echo ""
