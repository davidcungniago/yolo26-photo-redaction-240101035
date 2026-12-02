# Periksa Foto — final adapted submission

**David Cungniago · NIM 240101035**  
Machine Learning & Deep Learning: **Object Detection**, because **035 mod 7 = 0**.

Periksa Foto locates shipping labels and identity cards before a photo is shared. It proposes document boxes, lets the user correct them, previews solid redaction, and exports a flattened PNG. It does not read document text or guarantee privacy. Review the entire output before sharing.

## Quick start — no retraining

From a fresh clone, use Python 3.12 and PowerShell:

```powershell
git clone https://github.com/davidcungniago/yolo26-photo-redaction-240101035.git
cd yolo26-photo-redaction-240101035
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open **http://127.0.0.1:8000**. Linux/macOS: create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` instead. The default is **adapted YOLO26s**, loaded from `adaptation/runs/s/weights/best.pt`. For adapted YOLO26n comparison run `python app.py --variant n`; use `--variant s` for an explicit s selection. Both use input 224 x 224, confidence 0.5, CPU by default. `config/app.json` supplies the selection and thresholds. All checkpoints are tracked directly: a normal clone provides them, without Git LFS or a separate download.

1. **Buka foto**: open `adaptation/data/images/test/holdout_01.jpg` (**AI-generated**), or a JPEG/PNG/WebP up to 12 MB and 20 MP.
2. **Deteksi dokumen**: run detection. The left panel shows boxes and scores; the right shows the actual redaction preview.
3. Drag across the left photo to add a missing area. Click a numbered **Hapus** button to delete a wrong box. Manual boxes remain if detection runs again.
4. Inspect the right panel, then **Simpan PNG** to export `foto-disamarkan.png`. At least one box is required. Images are processed locally in memory; the server binds to localhost.

![AI-generated holdout example](adaptation/data/images/test/holdout_01.jpg)

## Checkpoints and provenance

| Stage | YOLO26n | YOLO26s |
| --- | --- | --- |
| Final adapted | `adaptation/runs/n/weights/best.pt` | `adaptation/runs/s/weights/best.pt` |
| Original experiment | `runs/n/weights/best.pt` | `runs/s/weights/best.pt` |
| Initial pretrained | `weights/yolo26n.pt` | `weights/yolo26s.pt` |

Verify original files with `SHA256SUMS.txt` and adapted files with `adaptation/SHA256SUMS.txt` (paths there are relative to adaptation/). In PowerShell, change into the respective directory and run:

```powershell
Get-Content SHA256SUMS.txt | ForEach-Object {
    $expected, $file = $_ -split '\s+', 2
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) { throw "Checksum mismatch: $file" }
    Write-Host "OK $file"
}
```

Initial weights: [official Ultralytics assets v8.4.0](https://github.com/ultralytics/assets/releases/tag/v8.4.0), [YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/). Applicable Ultralytics licence terms remain in effect. Integration reused supplied trained files; no training was run locally.

## Three distinct evidence sets

### 1. Original synthetic benchmark — original checkpoints only

Unchanged `evidence/metrics.json`: 100 template-composed test images, 132 targets. Dataset uses fictitious documents, names and addresses. The following values are copied exactly, without rounding. These are not adapted-model scores.

| Model | TP | FN | FP | Precision | Recall | mAP50 | mAP50-95 | Covered / 132 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original YOLO26n | 96 | 36 | 51 | 0.6530612244897959 | 0.7272727272727273 | 0.8103259022083158 | 0.6582029033383331 | 88 |
| Original YOLO26s | 114 | 18 | 45 | 0.7169811320754716 | 0.8636363636363636 | 0.9164046043172005 | 0.7873291303898851 | 113 |

The original experiment used 288 train, 64 validation, 100 test and 12 demo images, 18 head-training epochs, AdamW LR 0.0015, weight decay 0.0005, batch 12, input 224, seed 35, frozen backbone/neck. Best checkpoint: minimum validation loss. Confidence selection used validation (F1 fallback if precision 0.90 was not achieved). Original selected model s covered 113/132 targets. Mean CPU inference: n 19.13355192 ms; s 28.25086702 ms, AMD EPYC 9V74, one thread. Original timings and adaptation timings are separate runs and should not be treated as a controlled speed comparison.

### 2. AI-generated photorealistic holdout; 3. camera pilot

The six AI-generated holdout panels are photorealistic but are not camera photos. Adapted YOLO26s detects 6/6 targets there (TP 6, FN 0, FP 0). In the separate six-camera-photo pilot it detects 1/2 targets (TP 1, FN 1, FP 1): it detects the mock ID, misses the partly hand-covered shipping label, and incorrectly calls the printed product box an ID card. These observations do not establish real-world reliability. The camera pilot has only one target per class, four negatives, and was reused after earlier testing; no camera photo was used for training or checkpoint selection.

Exact imported measurements are in **`evidence/results.json`**, retained byte-for-byte from the supplied adaptation. All rows below use input 224 and confidence 0.5; `baseline` means the original checkpoint, `adapted` means the final adaptation.

| Set | Checkpoint | TP | FN | FP | Covered (6 px) | Covered (10%) | Mean ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| generated_holdout | baseline_n | 0 | 6 | 4 | 1/6 | 1/6 | 12.43784833332029 |
| generated_holdout | adapted_n | 5 | 1 | 0 | 4/6 | 5/6 | 11.647367833347744 |
| generated_holdout | baseline_s | 0 | 6 | 2 | 0/6 | 0/6 | 24.764418166644948 |
| generated_holdout | adapted_s | 6 | 0 | 0 | 2/6 | 6/6 | 22.51926349989238 |
| real_pilot | baseline_n | 0 | 2 | 0 | 0/2 | 0/2 | 15.29458466673835 |
| real_pilot | adapted_n | 0 | 2 | 1 | 0/2 | 0/2 | 15.249358833443694 |
| real_pilot | baseline_s | 0 | 2 | 1 | 0/2 | 0/2 | 26.787592500113533 |
| real_pilot | adapted_s | 1 | 1 | 1 | 0/2 | 1/2 | 26.583342666678316 |

Detection correctness requires matching class and IoU >=0.50. Coverage is a separate box-area proxy: at least 98% of a reference box covered by the union of solid masks. The final app expands automatic boxes by 10% of their longer side (rounded, minimum six pixels); manual boxes use six pixels. This adaptive margin was explored after inspecting fixed-margin results. For adapted YOLO26s it increases holdout coverage from 2/6 to 6/6 and camera coverage from 0/2 to 1/2, without changing detection counts. This is exploratory sample-specific evidence, not an independently validated safety guarantee.

The small/foreshortened label is partly occluded by a hand/tape. These are plausible failure factors, not a causal diagnosis. The model returned no label box: draw a manual box covering the label, inspect the right preview, then export. Remove false boxes such as the product-package ID prediction before sharing.

The supplied adaptation trained each head for 12 epochs, AdamW LR 0.0007, seed 35, batch 12, with frozen backbone/neck, initialized from the original best checkpoint. It contains 286 training images (including 48 original training samples), four validation panels and six holdout panels from a separate AI-generated sheet. Augmentations derive from 14 training source panels; validation derivatives do not overlap training. A separate generated sheet is still a limited, correlated test source.

Successful AI-generated output: [detection](adaptation/evidence/generated_examples/s/holdout_01_detected.jpg), [adaptive-margin redaction](adaptation/evidence/generated_examples/s/holdout_01_redacted.png). Camera predictions, misses, false positives and per-image coverage remain available for every photo in `evidence/results.json`.

## Assignment report and 2–3 minute demo

- [Final assignment PDF](docs/Periksa_Foto_Final_Report.pdf), with English narrative and all three evidence sets distinguished.
- [Printable report source](docs/Periksa_Foto_Final_Report.html), generated by `python build_submission_docs.py` directly from the evidence. Print to PDF with A4 / background graphics enabled to reproduce the PDF.
- [Timed 2:40 demo script](demo/DEMO.md): automatic redaction of a sample labeled AI-generated; camera-label failure; manual correction, preview and export. This is a recording script, not a claim that a video was recorded.
- `demo/CREDITS.txt` credits the resized CC BY 2.0 camera label preview. It is for illustrating the failure/correction workflow and is not the full-resolution benchmark input. Do not present inference on this resized copy as a rerun of the recorded pilot. The ID-card camera image is excluded from public demo assets.

The original raw camera pack stays local. `evidence/real_photo_test/manifest.csv` retains all source credits and usage notes; `results.json` uses the adaptation's own reference boxes. Older blocked-run annotations/status in `evidence/real_photo_test/` are historical preparation records, not the imported adaptation measurements. `LOCAL_VALIDATION.txt` records which integration checks passed and which remain blocked; archived measured results are not represented as fresh local inference.

## Reproduction and repository layout

Use a separate clone for commands that overwrite experiment outputs. The tracked datasets and checkpoints are sufficient for inference; regeneration is optional.

- Root `dataset.py`, `train.py`, `evaluate.py`, `report.py`, `data/`, `runs/`, `evidence/metrics.json` and `evidence/test_*.json` reproduce/preserve the original experiment. `python evaluate.py` reruns the original synthetic benchmark; it overwrites its evidence. `python report.py` is the historical six-page Indonesian baseline report generator, requiring `requirements-report.txt`, not the final report.
- `adaptation/` contains the supplied dataset, sheets, configs, epoch logs, checkpoints, preparation/training/evaluation code and recorded examples. From adaptation/ in a separate copy, `python prepare.py` reads original data at ../data; `python train.py n` or `s` starts from ../runs/; `python benchmark.py path/to/Foto_Nyata_Uji_YOLO26.zip` compares both stages and overwrites adaptation/evidence/results.json. None is required to launch the app.
- Root `evaluate_real_photos.py` is the earlier fixed-original-checkpoint pilot runner, not the adapted benchmark. Raw camera data is intentionally not distributed.
- Original manifest/seeds: `data/manifest.csv`; adaptation annotations: `adaptation/data/source_boxes.json`; camera references used for imported results: `adaptation/benchmark.py` REAL_BOXES. Original and adaptation camera annotations are approximate and differ slightly; do not mix their coverage scores.
- Dependency versions are pinned in `requirements.txt`; ReportLab for the historical report is in `requirements-report.txt`. The final HTML report builder uses the Python standard library.

The original assignment handout was not supplied. The report and demo cover the requirements stated in this repository's task description, with explicit limitations for synthetic/AI-generated data and the tiny reused camera pilot.
