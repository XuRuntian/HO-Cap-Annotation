"""Export rectified Ego images without running hand detection."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hocap_annotation.ego_rectification import rectify


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ego", type=Path, help="Capture's ego/ directory")
    parser.add_argument("output", type=Path, help="New directory for PNGs and calibration.npz")
    parser.add_argument("--stereo", action="store_true", help="Export synchronized pairs")
    args = parser.parse_args()
    rectify(args.ego, args.output, args.stereo)
