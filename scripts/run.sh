#!/bin/bash
# Quick experiment runner

echo "MPCE-Net v1 Quick Runner"
echo "======================="

case "$1" in
    "single")
        echo "Running single experiment..."
        python main.py --config configs/base.yaml
        ;;
    "benchmark")
        echo "Running 4-dataset benchmark..."
        python run_experiments.py --experiment benchmark
        ;;
    "ablation")
        echo "Running ablation study..."
        python run_experiments.py --experiment ablation
        ;;
    "test")
        echo "Running tests..."
        python -m pytest tests/ -v
        ;;
    *)
        echo "Usage: $0 [single|benchmark|ablation|test]"
        ;;
esac
