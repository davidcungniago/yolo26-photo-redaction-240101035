"""Apply a trained model to one image and save a flattened redaction preview."""
import argparse
from pathlib import Path

import torch
from PIL import Image
from ultralytics import YOLO

from redact import CLASS_NAMES, annotate, clean_image, predict, redact


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("photo", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("redacted.png"))
    parser.add_argument("--annotated", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with Image.open(args.photo) as source:
        image = clean_image(source)
    detections = predict(YOLO(args.weights), image, .50)
    for item in detections:
        print(CLASS_NAMES[item["class"]], f'{item["confidence"]:.1%}', item["box"])
    if detections:
        redact(image,detections,margin=None).save(args.output)
        if args.annotated is not None:
            annotate(image,detections).save(args.annotated)
        print(f"Preview saved to {args.output}. Review all regions before sharing.")
    else:
        print("No target detected. Review the original photo and redact manually if needed.")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
