# Periksa Foto — Photo Redaction with YOLO26

David Cungniago · Student ID (NIM) **240101035**  
Machine Learning & Deep Learning assignment: **Object Detection**, because **035 mod 7 = 0**.

Periksa Foto helps a user find shipping labels and identity cards before sharing a photo. The local application detects document regions, lets the user correct the proposed boxes, and exports a PNG with solid redactions. It does not read document text. Review the entire photo before sharing: missed documents and false positives remain possible.

All dataset scenes, documents, names, addresses and codes are **synthetic and fictitious**. The measured results describe this synthetic test set, not real camera photographs.

## Quick start from a fresh clone

Use Python 3.12. In PowerShell:

```powershell
git clone https://github.com/davidcungniago/yolo26-photo-redaction-240101035.git
cd yolo26-photo-redaction-240101035
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

On Linux/macOS, create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` for the same install and run commands. Open **http://127.0.0.1:8000**. The interface is in Indonesian:

1. **Buka foto** (Open photo): select `evidence/examples/s_demo_input.jpg`, or a JPEG, PNG or WebP up to 12 MB and 20 megapixels.
2. **Deteksi dokumen** (Detect documents): run the selected checkpoint. The left panel shows boxes and confidence scores.
3. Correct the boxes: drag over the left image to add a manual box; click the numbered **Hapus** (Delete) button below to remove a box. The right panel previews the redacted image. Manual boxes are retained when detection runs again.
4. **Simpan PNG** (Save PNG): export `foto-disamarkan.png`. Export becomes available once at least one redaction box exists. Inspect the right panel first.

The server binds to localhost and processes uploaded photos in memory. Default model selection and confidence thresholds are read from `evidence/metrics.json`; its selected model is YOLO26s. To compare models, run `python app.py --variant n` or `python app.py --variant s` in the activated environment.

![Synthetic demo input](evidence/examples/s_demo_input.jpg)

## Checkpoints: inference requires no training

Both trained checkpoints are tracked directly in Git. A normal clone includes them; no separate release, Git LFS download or training step is needed:

| Purpose | YOLO26n | YOLO26s |
| --- | --- | --- |
| Trained two-class detector | `runs/n/weights/best.pt` | `runs/s/weights/best.pt` |
| Original pretrained weights | `weights/yolo26n.pt` | `weights/yolo26s.pt` |

The initial weights are from the [official Ultralytics assets v8.4.0 release](https://github.com/ultralytics/assets/releases/tag/v8.4.0). See the [YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/) and applicable Ultralytics licence terms.

Verify all four files in PowerShell:

```powershell
Get-Content SHA256SUMS.txt | ForEach-Object {
    $expected, $file = $_ -split '\s+', 2
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) {
        throw "Checksum mismatch: $file"
    }
    Write-Host "OK $file"
}
```

On Linux use `sha256sum -c SHA256SUMS.txt`.

## Measured results

The values below are copied without rounding from `evidence/metrics.json`. Both models were tested on the same 100 synthetic images containing 132 target objects. Precision/recall use class-aware, one-to-one matching at IoU >= 0.5, with confidence 0.5 selected on validation data. mAP uses the Ultralytics validator. Coverage counts targets with at least 98% of their reference box covered by the union of solid redactions (including a six-pixel margin).

| Model | Confidence | Precision | Recall | mAP50 | mAP50–95 | Mean inference (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO26n | 0.5 | 0.6530612244897959 | 0.7272727272727273 | 0.8103259022083158 | 0.6582029033383331 | 19.13355192 |
| YOLO26s | 0.5 | 0.7169811320754716 | 0.8636363636363636 | 0.9164046043172005 | 0.7873291303898851 | 28.25086702 |

| Model | TP | FN | FP | Targets covered >=98% |
| --- | ---: | ---: | ---: | ---: |
| YOLO26n | 96 | 36 | 51 | 88 / 132 |
| YOLO26s | 114 | 18 | 45 | 113 / 132 |

YOLO26s is selected by the existing rule: maximize covered targets, then minimize false negatives, then latency. This choice uses test outcomes and is a prototype comparison, not an independent estimate of a model selected before testing. The original goal (at least 85% target coverage and mean latency at most 300 ms) is met on this synthetic set by YOLO26s. Coverage can be inflated by overly large boxes; it does not measure text readability.

Measurements used an AMD EPYC 9V74 CPU, one thread, Python 3.12.16, PyTorch 2.7.1+cpu and Ultralytics 8.4.225. Timing follows ten warm-up calls and excludes file reading, drawing and PNG export. Results are automatic, before manual correction. Hardware and software differences affect rerun latency.

### Successful redaction

YOLO26s, `test_003.jpg`: two true positives, no false positives or missed targets, and both reference boxes sufficiently covered. [Input](evidence/examples/s_sukses_1_input.jpg) · [Detection](evidence/examples/s_sukses_1_deteksi.jpg).

![Successful solid redaction](evidence/examples/s_sukses_1_redaksi.png)

### Failure case

YOLO26s, `test_073.jpg`: zero true positives, two missed targets and two false positives. Only one reference box meets the coverage criterion. This illustrates why users must inspect the preview, remove incorrect boxes and add missing ones. [Input](evidence/examples/s_gagal_1_input.jpg) · [Detection](evidence/examples/s_gagal_1_deteksi.jpg).

![Failure case requiring manual correction](evidence/examples/s_gagal_1_redaksi.png)

## Reproduce evaluation

Keep the recorded evidence intact by running evaluation in a separate clone. With the dependencies installed and trained checkpoints already present, run from that clone's root:

```powershell
python evaluate.py
```

This reselects validation confidence thresholds, evaluates both existing checkpoints and writes `evidence/metrics.json`, `evidence/test_n.json`, `evidence/test_s.json` and examples. It overwrites existing evaluation outputs, so preserve the original commit. No training is required. Candidate confidence thresholds are 0.10 through 0.50: maximize recall with precision >=0.90, or use maximum F1 if no candidate qualifies. Neither model met the validation precision target, so both used the F1 fallback.

## Dataset and recorded training

`data/` contains 288 training, 64 validation, 100 test and 12 demo images, YOLO-format labels and `dataset.yaml`. `data/manifest.csv` records seeds, templates, conditions and class counts. Splits have distinct seeds/template combinations but share the generator and base assets; this is not a real-world generalization benchmark.

`dataset.py --root data-new` generates a new dataset without overwriting the original. It uses Pillow/NumPy and DejaVu Sans on Linux, with a fallback font elsewhere; use the tracked dataset for the recorded pixels.

Training was completed for both models: frozen backbone/neck, trainable detection head, 224 × 224 input, batch 12, 18 epochs, AdamW, learning rate 0.0015, weight decay 0.0005 and seed 35. The checkpoint with minimum validation loss was retained. Configurations and epoch logs are in `runs/n/` and `runs/s/`. For methodology reproduction only, `python train.py n` and `python train.py s` rerun training and overwrite those checkpoints/logs; do this only in a separate clone. Normal inference and evaluation use the supplied checkpoints.

## Report and repository guide

`report.py` is the six-page Indonesian technical report source. It covers problem definition, identity/task calculation, synthetic data and annotation, methods, results, four visual error analyses, model choice, limitations and references. To render it from the repository root:

```powershell
python -m pip install -r requirements-report.txt
python report.py
```

It produces `Laporan_YOLO26_Periksa_Foto.pdf`. The PDF is generated locally rather than distributed separately. Windows uses Arial; Linux uses DejaVu Sans. Set `PERIKSA_FONT_DIR` to a folder containing `DejaVuSans.ttf` and `DejaVuSans-Bold.ttf` if necessary. Report numbers are read from the measured evidence. The original assignment handout is not included, so rubric compliance is assessed against the requirements supplied with this project.

- `app.py`, `index.html`, `redact.py`: local server, browser workflow, inference and redaction.
- `dataset.py`, `train.py`, `evaluate.py`: dataset generation, training and evaluation.
- `requirements.txt`, `requirements-report.txt`: pinned application and report dependencies.
- `runs/`, `weights/`, `SHA256SUMS.txt`: trained/original weights, configs, training logs and hashes.
- `evidence/metrics.json`, `evidence/test_*.json`: aggregate metrics, per-image ground truth/predictions and timings.
- `evidence/examples/`: demo images, successful cases and failures for both models.
- `LOCAL_VALIDATION.txt`: checks performed locally and remaining runtime blockers.
