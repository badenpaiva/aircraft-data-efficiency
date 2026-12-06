"""Fetch the study's detector weights (official Ultralytics assets) and report the device.

Run after pip install -r requirements-study.txt. A study plan records the weights' hashes, so the
files must exist before `detection_study.py plan`.

Usage: python scripts/setup_detection_study.py [--config config/detection_study.yaml]
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import yaml
from detection_pipeline import describe_device, resolve, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default='config/detection_study.yaml')
    args = parser.parse_args()
    from ultralytics import YOLO
    models = yaml.safe_load(resolve(args.config).read_text())['models']
    for name, spec in models.items():
        YOLO(str(resolve(spec['weights'])))  # downloads the official asset beside the repository if missing
        print(f"{name}: {spec['weights']} sha256 {sha256(resolve(spec['weights']))}")
    print(describe_device())


if __name__ == '__main__':
    main()
