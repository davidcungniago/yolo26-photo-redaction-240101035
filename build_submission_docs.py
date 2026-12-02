"""Build final English README, timed demo script and printable assignment report from evidence."""
import base64
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def md_table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |'] + ['| '+' | '.join(map(str,row))+' |' for row in rows])

def html_table(headers, rows):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'

def main():
    baseline=json.loads((ROOT/'evidence/metrics.json').read_text())
    results=json.loads((ROOT/'evidence/results.json').read_text())
    original=[]
    for key,m in baseline['models'].items():
        original.append(['Original YOLO26'+key,m['tp'],m['fn'],m['fp'],m['precision'],m['recall'],m['box_map50'],m['box_map5095'],m['covered']])
    headers=['Model','TP','FN','FP','Precision','Recall','mAP50','mAP50-95','Covered / 132']
    trial_headers=['Set','Checkpoint','TP','FN','FP','Covered (6 px)','Covered (10%)','Mean ms']
    trials=[]
    for domain, models in results['sets'].items():
        for tag,m in models.items():
            targets=sum(row['target'] is not None for row in m['images'])
            trials.append([domain,tag,m['tp'],m['fn'],m['fp'],f"{m['covered']}/{targets}",f"{m['padded_covered']}/{targets}",m['mean_ms']])
    pdf_original_headers = ['Metric', 'Original YOLO26n', 'Original YOLO26s']
    pdf_original = [[label, baseline['models']['n'][key], baseline['models']['s'][key]] for label,key in [('TP','tp'),('FN','fn'),('FP','fp'),('Precision','precision'),('Recall','recall'),('mAP50','box_map50'),('mAP50-95','box_map5095'),('Covered / 132','covered')]]
    pdf_trials = [row[:-1]+[f'{row[-1]:.2f}'] for row in trials]
    common = '''The six AI-generated holdout panels are photorealistic but are not camera photos. Adapted YOLO26s detects 6/6 targets there (TP 6, FN 0, FP 0). In the separate six-camera-photo pilot it detects 1/2 targets (TP 1, FN 1, FP 1): it detects the mock ID, misses the partly hand-covered shipping label, and incorrectly calls the printed product box an ID card. These observations do not establish real-world reliability. The camera pilot has only one target per class, four negatives, and was reused after earlier testing; no camera photo was used for training or checkpoint selection.'''
    coverage = '''Detection correctness requires matching class and IoU >=0.50. Coverage is a separate box-area proxy: at least 98% of a reference box covered by the union of solid masks. The final app expands automatic boxes by 10% of their longer side (rounded, minimum six pixels); manual boxes use six pixels. This adaptive margin was explored after inspecting fixed-margin results. For adapted YOLO26s it increases holdout coverage from 2/6 to 6/6 and camera coverage from 0/2 to 1/2, without changing detection counts. This is exploratory sample-specific evidence, not an independently validated safety guarantee.'''
    readme=f'''# Periksa Foto — final adapted submission

**David Cungniago · NIM 240101035**  
Machine Learning & Deep Learning: **Object Detection**, because **035 mod 7 = 0**.

Periksa Foto locates shipping labels and identity cards before a photo is shared. It proposes document boxes, lets the user correct them, previews solid redaction, and exports a flattened PNG. It does not read document text or guarantee privacy. Review the entire output before sharing.

## Quick start — no retraining

From a fresh clone, use Python 3.12 and PowerShell:

```powershell
git clone https://github.com/davidcungniago/yolo26-photo-redaction-240101035.git
cd yolo26-photo-redaction-240101035
py -3.12 -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt
.\\.venv\\Scripts\\python.exe app.py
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
Get-Content SHA256SUMS.txt | ForEach-Object {{
    $expected, $file = $_ -split '\\s+', 2
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) {{ throw "Checksum mismatch: $file" }}
    Write-Host "OK $file"
}}
```

Initial weights: [official Ultralytics assets v8.4.0](https://github.com/ultralytics/assets/releases/tag/v8.4.0), [YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/). Applicable Ultralytics licence terms remain in effect. Integration reused supplied trained files; no training was run locally.

## Three distinct evidence sets

### 1. Original synthetic benchmark — original checkpoints only

Unchanged `evidence/metrics.json`: 100 template-composed test images, 132 targets. Dataset uses fictitious documents, names and addresses. The following values are copied exactly, without rounding. These are not adapted-model scores.

{md_table(headers,original)}

The original experiment used 288 train, 64 validation, 100 test and 12 demo images, 18 head-training epochs, AdamW LR 0.0015, weight decay 0.0005, batch 12, input 224, seed 35, frozen backbone/neck. Best checkpoint: minimum validation loss. Confidence selection used validation (F1 fallback if precision 0.90 was not achieved). Original selected model s covered 113/132 targets. Mean CPU inference: n {baseline['models']['n']['mean_ms']} ms; s {baseline['models']['s']['mean_ms']} ms, AMD EPYC 9V74, one thread. Original timings and adaptation timings are separate runs and should not be treated as a controlled speed comparison.

### 2. AI-generated photorealistic holdout; 3. camera pilot

{common}

Exact imported measurements are in **`evidence/results.json`**, retained byte-for-byte from the supplied adaptation. All rows below use input {results['input']} and confidence {results['confidence']}; `baseline` means the original checkpoint, `adapted` means the final adaptation.

{md_table(trial_headers,trials)}

{coverage}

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
'''
    (ROOT/'README.md').write_text(readme,encoding='utf-8')
    demo='''# Periksa Foto — 2:40 assignment demonstration

Use the final root app (`python app.py`, adapted YOLO26s). This file is the
recording plan and narration; no completed video is claimed. Use only the
supplied fictitious AI-generated sample and the credited CC BY 2.0 camera
shipping-label photo. Do not show the restricted-use camera ID-card image.
Keep a visible caption on every AI-generated scene.

| Time | Action and narration |
| --- | --- |
| 0:00–0:20 | Introduce David Cungniago, 240101035, 035 mod 7 = 0 / Object Detection. Explain shipping-label and ID-card redaction; review is required. |
| 0:20–0:35 | Show the default adapted YOLO26s badge. Explain input 224 and confidence 0.5. Open adaptation/data/images/test/holdout_01.jpg. Caption: AI-GENERATED PHOTOREALISTIC SAMPLE — NOT A CAMERA PHOTO. |
| 0:35–1:05 | Click Deteksi dokumen. Show the proposed label box and right redaction preview; export with Simpan PNG. Open the exported PNG. Say the supplied measured holdout result is TP 6 / 6, FP 0, with 6 / 6 coverage using the explored adaptive margin. |
| 1:05–1:25 | Show the cleared camera-label photo with attribution: Meanwell Packaging, CC BY 2.0, source in CREDITS.txt. Explain that the archived full-resolution camera pilot missed this partly hand-covered label. If using camera_label_preview.jpg, visibly mark it RESIZED CAMERA PREVIEW and do not claim its live prediction reproduces the full-resolution experiment. |
| 1:25–2:05 | On the original cleared photo when available, run detection and inspect what it actually returns. The expected archived failure is no label box. Do not stage/clear a successful prediction to impersonate a failure. If the runtime/photo is unavailable, explicitly show the archived results.json failure row and label it RECORDED EVIDENCE, then demonstrate manual correction on the resized preview as a separate illustration. Drag a tight manual box over the whole label on the left; inspect the solid right preview. Delete a mistaken box with Hapus. |
| 2:05–2:25 | Export the corrected PNG and inspect it. Explain that manual correction is excluded from reported model metrics; mask coverage is a box-area proxy, not proof all sensitive text is hidden. |
| 2:25–2:40 | Show the three distinct evidence sets. Original template benchmark: original models only. AI-generated holdout: adapted s 6/6 targets. Camera pilot: adapted s 1/2, one false positive on product packaging. One target per class is only a pilot. End with README and report paths. |

Preflight: verify hashes, install dependencies, launch app, check loading and
actual detection, rehearse box correction and PNG export. If inference is
unavailable, label the automatic portion as recorded evidence rather than a
live run. Live model verification remains blocked as recorded in LOCAL_VALIDATION.txt.
'''
    (ROOT/'demo/DEMO.md').write_text(demo,encoding='utf-8')
    sections=[
      ('1 · Purpose and task', f'''<h1>Periksa Foto</h1><h2>Object detection before photo sharing</h2><p class="lead">Final adapted submission · David Cungniago · 240101035</p><p><b>035 mod 7 = 0 → Object Detection.</b></p><p>Detect shipping labels and identity cards; inspect boxes, correct mistakes, preview solid redactions and export PNG. The application does not read document text and cannot guarantee privacy.</p><h2>Submission contents</h2><p>Runnable source and both trained models; pinned dependencies; original and adaptation datasets, configs and logs; per-image evidence; English README; this report; 2:40 demo script with credits.</p><h2>Final configuration</h2><p>Adapted YOLO26s is the app default. YOLO26n remains available with --variant n. Input: 224 × 224. Confidence: 0.5. CPU, one thread. No retraining is needed: adapted checkpoints are tracked under adaptation/runs/.</p><h2>Scope</h2><p>Three separate evidence sets are reported: original template-based synthetic benchmark, AI-generated photorealistic holdout, and a six-photo camera pilot. Their scores must not be pooled.</p>'''),
      ('2 · Data and experimental design', '''<h2>Original synthetic experiment</h2><p>Fictitious documents rendered with Pillow and NumPy. Split: 288 train, 64 validation, 100 test and 12 demo. YOLO-format axis-aligned boxes, normalized to 640 × 640 images. Manifest records seeds, conditions and class counts. Splits share the generator/base assets, so this is not a real-world benchmark.</p><h2>Supplied adaptation</h2><p>AI-generated photorealistic source sheets: 14 training panels with augmentations, four validation panels without shared training derivatives, six test panels from a separate holdout sheet. Training contains 286 images, including 48 original training samples. Three holdout targets per class.</p><h2>Camera pilot</h2><p>Six publicly sourced photographs: one mock ID card, one shipping label and four negatives. The same small pilot was reused after earlier testing. It was not used to train or select checkpoints. Reference boxes are approximate visual annotations, including the partly occluded label. Evidence/result coordinates come from adaptation/benchmark.py, not the older blocked local pilot.</p><h2>Data ethics and credits</h2><p>Generated documents use fictitious identities. Camera credits and licence notes are retained in evidence/real_photo_test/manifest.csv. The public demo uses only the Meanwell Packaging label photo (CC BY 2.0), credited and marked resized. The MIDV camera ID image is excluded from demo assets.</p>'''),
      ('3 · Models and evaluation', f'''<h2>Training already completed</h2><p>Original heads: 18 epochs, AdamW LR 0.0015, batch 12, weight decay 0.0005, seed 35. Adaptation initializes from original best checkpoints: 12 head-training epochs, AdamW LR 0.0007, same batch/seed and frozen backbone/neck. Minimum validation loss selects each checkpoint. Integration reuses supplied trained files.</p><h2>Detection and coverage</h2><p>{coverage}</p><h2>Fixed comparison</h2><p>Both original and adapted models in results.json use confidence 0.5, input 224 and the same predict preprocessing. Per-image records include detections, scores, timing, TP/FN/FP and fixed/adaptive coverage. Zero-detection and negative images are retained.</p><h2>Reproducibility</h2><p>Original hashes: SHA256SUMS.txt. Adapted hashes: adaptation/SHA256SUMS.txt. Original evidence is unchanged; imported results.json is copied byte-for-byte. See README for commands and output-overwrite precautions. Initial weights: Ultralytics assets v8.4.0; architecture: docs.ultralytics.com/models/yolo26/.</p>'''),
      ('4 · Original synthetic benchmark', f'''<h2>100 images · 132 targets · original checkpoints</h2>{html_table(pdf_original_headers,pdf_original)}<p>All values are copied exactly from evidence/metrics.json. The adapted models were not measured on this original test set in the supplied adaptation; do not attribute these scores to them.</p><p>Original mean inference latency (one CPU thread, AMD EPYC 9V74): n {baseline['models']['n']['mean_ms']} ms; s {baseline['models']['s']['mean_ms']} ms. Original model selection prioritized covered targets, then FN, then latency. Original s covers 113/132 objects; the original goal of 85% coverage and mean latency ≤300 ms was met on this synthetic set only.</p><h2>Interpretation</h2><p>Precision/recall depend on class-aware IoU matching at confidence 0.5. mAP comes from the Ultralytics validator. Coverage uses six-pixel padding here. Larger boxes can improve coverage while obscuring unnecessary content. These metrics do not measure text readability or generalization to real photos.</p>'''),
      ('5 · Adaptation results and error analysis', f'''<h2>Imported evidence/results.json</h2>{html_table(trial_headers,pdf_trials)}<p>Report latencies rounded to two decimals; exact values remain in README and results.json.</p><p>{common}</p><p><b>Missed shipping label:</b> no detection on camera image 02_label_pengiriman.jpg. A hand/tape occludes a small foreshortened document. These are plausible contributing factors, not a proven diagnosis. The false camera detection is the printed product package labeled as an ID card.</p><p><b>Coverage distinction:</b> adapted s detects 6/6 generated targets but fixed-margin coverage is only 2/6. Adaptive-margin coverage is 6/6; camera coverage becomes 1/2. The margin was explored after inspecting outputs. Recorded latency values are from their own run and are not directly comparable with the original benchmark's timings.</p>'''),
      ('6 · Application, demo and limitations', '''<h2>Human review workflow</h2><p>Open photo → detect → inspect both panels → add missing boxes by dragging on the left → remove wrong boxes with numbered Hapus controls → inspect preview → export PNG. Manual correction is not included in automatic metrics. If the label is missed, a manual box must cover the whole label before sharing.</p><h2>2:40 demo</h2><p>0:00 identity/purpose; 0:20 visibly labeled AI-generated holdout sample; 0:35 detection, preview and PNG; 1:05 credited camera-label failure; 1:25 manual correction and delete control; 2:05 corrected export; 2:25 explain all three evidence sets and limitations. Full narration and runtime fallback are in demo/DEMO.md. A script is supplied; no finished video is claimed.</p><h2>Verification limits</h2><p>Checkpoint hashes and imported evidence consistency are verified. The local runtime lacks PyTorch/Ultralytics; model inference cannot be freshly verified here. Browser photo loading, manual correction and PNG export are tested separately. Read LOCAL_VALIDATION.txt for exact checks and any replay/mock use. Archived results are not a fresh local evaluation.</p><h2>Conclusion</h2><p>Adapted YOLO26s is a useful assignment prototype on generated samples. It misses one of two camera targets and has one camera false positive. Retain manual review, gather independent camera data, and validate the margin before making performance or privacy claims.</p><h2>Sources</h2><p>Ultralytics: docs.ultralytics.com/models/yolo26/ · github.com/ultralytics/assets/releases/tag/v8.4.0. Camera label: Meanwell Packaging, Wikimedia Commons “Sticking a label onto a parcel for shipping”, CC BY 2.0 (creativecommons.org/licenses/by/2.0/), resized demo preview. Complete camera credits: manifest.csv.</p>''')]
    css='''@page {size:A4;margin:16mm}*{box-sizing:border-box}body{font:11pt Arial,sans-serif;color:#172c40;margin:0}section{height:260mm;page-break-after:always;position:relative;padding-top:8mm}section:last-child{page-break-after:auto}header{font-size:10pt;color:#137465;border-bottom:2px solid #137465;padding-bottom:8px}h1{font-size:34pt;margin:22px 0}h2{font-size:15pt;margin:20px 0 8px}p{line-height:1.52;margin:10px 0}table{border-collapse:collapse;width:100%;font-size:7.7pt;table-layout:fixed;overflow-wrap:anywhere}td,th{border-bottom:1px solid #ccc;padding:6px 4px;text-align:left}th{background:#173148;color:white}tr:nth-child(even){background:#eef4f7}.lead{font-size:16pt}footer{position:absolute;bottom:0;font-size:9pt;color:#567}'''
    body=''.join(f'<section><header>ML &amp; DL · David Cungniago · 240101035 | {title}</header>{content}<footer>Periksa Foto · Final adapted submission · {i}/6</footer></section>' for i,(title,content) in enumerate(sections,1))
    (ROOT/'docs/Periksa_Foto_Final_Report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Periksa Foto — Final Report</title><style>'+css+'</style><body>'+body+'</body></html>',encoding='utf-8')
    print('Built README.md, demo/DEMO.md and docs/Periksa_Foto_Final_Report.html from recorded evidence')

if __name__=='__main__':
    main()
