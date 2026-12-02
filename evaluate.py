"""Validation-only threshold selection, test metrics, timing and examples."""
import csv
import json
import platform
import shutil
import statistics
import time
import tempfile
from collections import Counter
from pathlib import Path

import torch
import yaml
from PIL import Image
from ultralytics import YOLO, __version__

from redact import annotate, clean_image, predict, redact

DATA = Path("data").resolve()
OUT = Path("evidence")
THRESHOLDS = (.10, .15, .20, .25, .30, .35, .40, .50)
THREADS = 1


def ground_truth(path):
    labels = DATA / "labels" / path.parent.name / f"{path.stem}.txt"
    result = []
    for line in labels.read_text().splitlines():
        cls, x, y, w, h = map(float, line.split())
        result.append({"class": int(cls), "box": [(x-w/2)*640, (y-h/2)*640,
                                                    (x+w/2)*640, (y+h/2)*640]})
    return result


def overlap(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def area(a):
    return (a[2]-a[0])*(a[3]-a[1])


def score(actual, predicted):
    unmatched = set(range(len(actual)))
    matched = 0
    for item in sorted(predicted, key=lambda p: -p["confidence"]):
        options = []
        for i in sorted(unmatched):
            target = actual[i]
            if item["class"] == target["class"]:
                a, b = item["box"], target["box"]
                intersect = overlap(a, b)
                options.append((intersect/(area(a)+area(b)-intersect), i))
        if options:
            iou, i = max(options)
            if iou >= .5:
                unmatched.remove(i)
                matched += 1
    return {"tp": matched, "fn": len(unmatched), "fp": len(predicted)-matched}


def coverage(actual, predicted):
    # Rasterized union of the exact output redaction rectangles.
    import numpy as np
    from redact import rectangle
    mask = np.zeros((640, 640), dtype=bool)
    for item in predicted:
        l,t,r,b = rectangle((640,640), item["box"], 6)
        mask[t:b+1, l:r+1] = True
    covered = 0
    for item in actual:
        l,t,r,b = rectangle((640,640), item["box"])
        covered += mask[t:b+1, l:r+1].mean() >= .98
    return int(covered)


def total(rows):
    out = Counter()
    for row in rows:
        out.update({key: row[key] for key in ("tp", "fn", "fp")})
    return {**out, "precision": out["tp"]/max(1, out["tp"]+out["fp"]),
            "recall": out["tp"]/max(1, out["tp"]+out["fn"])}


def collect(model, split, confidence, timing=False):
    rows = []
    for path in sorted((DATA / "images" / split).glob("*.jpg")):
        with Image.open(path) as file:
            image = clean_image(file)
        start = time.perf_counter_ns()
        predicted = predict(model, image, confidence)
        ms = (time.perf_counter_ns()-start)/1e6
        rows.append({"path": str(path.relative_to(DATA)), "actual": ground_truth(path),
                     "predicted": predicted, **({"ms": ms} if timing else {})})
    return rows


def examples(model, variant, threshold, test):
    directory = OUT / "examples"
    directory.mkdir(exist_ok=True)
    good = [row for row in test if row["tp"] and not row["fn"] and not row["fp"]
            and row["covered"] == len(row["actual"])]
    bad = [row for row in test if row["fn"] or row["fp"] or row["covered"] < len(row["actual"])]
    good.sort(key=lambda row: -len(row["actual"]))
    bad.sort(key=lambda row: (-int(row["fn"] > 0), -row["fn"], -row["fp"]))
    groups = [(f"sukses_{i}", row) for i, row in enumerate(good[:2], 1)]
    groups += [(f"gagal_{i}", row) for i, row in enumerate(bad[:2], 1)]
    demos = collect(model, "demo", threshold)
    demo = next((row for row in demos if len(row["actual"]) == 2
                 and score(row["actual"], row["predicted"]) == {"tp":2,"fn":0,"fp":0}
                 and coverage(row["actual"], row["predicted"]) == 2), demos[0])
    groups.append(("demo", demo))
    records = {}
    for name, row in groups:
        with Image.open(DATA / row["path"]) as f:
            image = clean_image(f)
        prefix = directory / f"{variant}_{name}"
        shutil.copyfile(DATA / row["path"], str(prefix)+"_input.jpg")
        annotate(image, row["predicted"]).save(str(prefix)+"_deteksi.jpg")
        redact(image, row["predicted"]).save(str(prefix)+"_redaksi.png")
        records[name] = row
    return records


def main():
    torch.set_num_threads(THREADS)
    OUT.mkdir(exist_ok=True)
    with (DATA / "manifest.csv").open() as f:
        conditions = {r["image"]:r["condition"] for r in csv.DictReader(f)}
    cpu = next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor()) if Path("/proc/cpuinfo").exists() else platform.processor()
    report = {"device": cpu, "threads": THREADS, "python": platform.python_version(),
              "torch": torch.__version__, "ultralytics": __version__, "models": {}}
    for variant in ("n", "s"):
        model = YOLO(f"runs/{variant}/weights/best.pt")
        trial = collect(model, "val", THRESHOLDS[0])
        choices = []
        for threshold in THRESHOLDS:
            val = total(score(r["actual"], [p for p in r["predicted"] if p["confidence"] >= threshold])
                        for r in trial)
            choices.append({"threshold": threshold, **val})
        eligible = [row for row in choices if row["precision"] >= .90]
        if eligible:
            best = max(eligible, key=lambda r: (r["recall"], r["precision"], r["threshold"]))
        else:
            best = max(choices, key=lambda r: (2*r["precision"]*r["recall"] /
                       max(1e-9,r["precision"]+r["recall"]), r["recall"]))
        threshold = best["threshold"]
        # Resolve dataset paths independently of Ultralytics' configured datasets directory.
        with tempfile.TemporaryDirectory() as tmp:
            config = yaml.safe_load((DATA / "dataset.yaml").read_text(encoding="utf-8"))
            config["path"] = DATA.as_posix()
            config_path = Path(tmp) / "dataset.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            results = model.val(data=str(config_path), split="test", imgsz=224,
                                batch=16, workers=0, device="cpu", rect=False, conf=.001,
                                plots=False, verbose=False, project=str(OUT.resolve()), name=variant)
        for _ in range(10):
            with Image.open(DATA / trial[0]["path"]) as file:
                predict(model, clean_image(file), threshold)
        test = collect(model, "test", threshold, True)
        for row in test:
            row.update(score(row["actual"], row["predicted"]))
            row["covered"] = coverage(row["actual"], row["predicted"])
            row["condition"] = conditions[Path(row["path"]).name]
        aggregate = total(test)
        by_condition = {}
        for condition in sorted({r["condition"] for r in test}):
            rows = [r for r in test if r["condition"] == condition]
            by_condition[condition] = {**total(rows), "covered": sum(r["covered"] for r in rows)}
        report["models"][variant] = {**aggregate, "threshold": threshold, "validation": choices,
            "box_map5095": results.box.map, "box_map50": results.box.map50,
            "per_class_map": results.box.maps.tolist(), "covered": sum(r["covered"] for r in test),
            "mean_ms": statistics.mean(r["ms"] for r in test),
            "median_ms": statistics.median(r["ms"] for r in test),
            "p95_ms": statistics.quantiles([r["ms"] for r in test], n=100)[94],
            "by_condition": by_condition, "examples": examples(model, variant, threshold, test)}
        (OUT / f"test_{variant}.json").write_text(json.dumps(test, indent=2))
    report["selected"] = min(report["models"], key=lambda v: (
        -report["models"][v]["covered"], report["models"][v]["fn"],
        report["models"][v]["mean_ms"]))
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
