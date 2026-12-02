"""Fine-tune both branches of the YOLO26 Detect head on cached frozen features."""
import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.loss import E2ELoss

SIZE = 224
BATCH = 12


def cache_features(model, split, device):
    files = sorted(Path(f"data/images/{split}").glob("*.jpg"))
    features, targets = [], []

    def capture(module, inputs):
        features.extend(t.detach().cpu() for t in inputs[0])

    hook = model.model[-1].register_forward_pre_hook(capture)
    try:
        with torch.no_grad():
            for offset in range(0, len(files), BATCH):
                images = []
                for path in files[offset:offset+BATCH]:
                    with Image.open(path) as f:
                        images.append(np.array(f.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)))
                    label = Path(f"data/labels/{split}/{path.stem}.txt")
                    targets.append(torch.tensor([list(map(float, row.split())) for row in label.read_text().splitlines()],
                                                dtype=torch.float32).reshape(-1, 5))
                model(torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(device).float()/255)
    finally:
        hook.remove()
    return [torch.cat(features[level::3]) for level in range(3)], targets


def batches(cache, order, device):
    features, targets = cache
    for offset in range(0, len(order), BATCH):
        indices = order[offset:offset+BATCH]
        labels = [targets[i] for i in indices]
        rows = torch.cat(labels)
        batch = {"batch_idx": torch.repeat_interleave(torch.arange(len(indices)),
                  torch.tensor([len(label) for label in labels])).to(device),
                 "cls": rows[:, :1].to(device), "bboxes": rows[:, 1:].to(device)}
        yield [feature[indices].to(device) for feature in features], batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=("n","s"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(35)
    rng = np.random.default_rng(35)
    weights = Path(f"../runs/{args.variant}/weights/best.pt")
    pretrained = YOLO(weights).model
    model = DetectionModel(copy.deepcopy(pretrained.yaml), nc=2, verbose=False)
    model.load(pretrained)
    model.args = copy.copy(DEFAULT_CFG)
    model.args.epochs = args.epochs
    model.names = {0: "label_pengiriman", 1: "kartu_identitas"}
    model = model.to(args.device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    head = model.model[-1]
    for parameter in head.parameters():
        parameter.requires_grad_(True)
    train = cache_features(model, "train", args.device)
    val = cache_features(model, "val", args.device)
    print("Frozen features cached", flush=True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0007, weight_decay=.0005)
    criterion = E2ELoss(model)
    path = Path(f"runs/{args.variant}")
    (path / "weights").mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps({"epochs": args.epochs, "batch": BATCH,
        "imgsz": SIZE, "optimizer":"AdamW", "lr":.0007, "weight_decay":.0005,
        "seed":35, "device":args.device, "trainable":"YOLO26 Detect head", "initial":str(weights)}, indent=2))
    best = float("inf")
    with (path / "head_training.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(("epoch", "train_loss_per_image", "validation_loss_per_image"))
        for epoch in range(1, args.epochs+1):
            head.train()
            train_loss = 0
            for features, targets in batches(train, rng.permutation(len(train[1])).tolist(), args.device):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(head(features), targets)[0].sum()
                (loss / len(features[0])).backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 10.)
                optimizer.step()
                train_loss += loss.item()
            # Use validation-loss in training-output mode with frozen BN statistics.
            for layer in head.modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    layer.eval()
            with torch.no_grad():
                val_loss = sum(criterion(head(feats), target)[0].sum().item()
                               for feats,target in batches(val, list(range(len(val[1]))), args.device))
            value = val_loss / len(val[1])
            log.writerow((epoch, train_loss/len(train[1]), value))
            f.flush()
            print(f"{args.variant} epoch {epoch}/{args.epochs} train={train_loss/len(train[1]):.4f} val={value:.4f}",
                  flush=True)
            if value < best:
                best = value
                checkpoint = copy.deepcopy(model).cpu().eval()
                torch.save({"model": checkpoint, "epoch": epoch, "train_args": {"imgsz": SIZE, "task":"detect"}},
                           path / "weights/best.pt")


if __name__ == "__main__":
    main()
