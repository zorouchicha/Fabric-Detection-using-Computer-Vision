import argparse

from src.config import CONFIDENCE_THRESHOLD
from src.inference import run_inference


def main():
    parser = argparse.ArgumentParser(description="YOLO11n fabric defect inference.")
    parser.add_argument("--input", required=True, help="Path to an image or folder of images.")
    parser.add_argument("--conf", type=float, default=CONFIDENCE_THRESHOLD)
    args = parser.parse_args()
    run_inference("yolo", args.input, args.conf)


if __name__ == "__main__":
    main()
