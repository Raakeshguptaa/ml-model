#!/usr/bin/env python
"""
run_training.py
---------------
Standalone script to train the hospital patient forecasting model.

Usage:
    python run_training.py [--data_path DATA_PATH]

Example:
    python run_training.py
    python run_training.py --data_path data/full_data.csv
"""

import sys
import argparse
import os

sys.path.insert(0, os.path.dirname(__file__))

from models.train import train_model


def main():
    parser = argparse.ArgumentParser(
        description="Train the hospital patient forecasting model"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="data/full_data.csv",
        help="Path to training data CSV file"
    )
    
    args = parser.parse_args()
    
    print(f"\n🏥 Starting training with data from: {args.data_path}\n")
    
    result = train_model(data_path=args.data_path)
    
    if result["status"] == "success":
        print(f"\n✅ Training completed successfully!")
        print(f"   Model saved to: {result['model_path']}")
        print(f"   Metrics: MAE={result['metrics']['mae']:.2f}, RMSE={result['metrics']['rmse']:.2f}, R²={result['metrics']['r2']:.4f}")
        return 0
    else:
        print(f"\n❌ Training failed: {result.get('message', 'Unknown error')}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
