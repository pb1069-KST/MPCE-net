#!/bin/bash
# MPCE-Net v1 Setup Script

echo "Setting up MPCE-Net v1 environment..."

# Install requirements
pip install -r requirements.txt

# Create necessary directories
mkdir -p data/datasets
mkdir -p outputs/experiments
mkdir -p outputs/results

# Run basic tests
echo "Running basic tests..."
python3 -m pytest tests/ -v

echo "Setup complete! You can now run experiments with:"
echo "  python3 main.py --config configs/base.yaml"
echo "  python3 run_experiments.py --experiment benchmark"
