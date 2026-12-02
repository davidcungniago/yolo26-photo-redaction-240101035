"""Fixed-checkpoint camera-photo pilot, independent of the synthetic benchmark."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from redact import clean_image, predict, redact, annotate, rectangle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'evidence/real_photo_test'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assess(actual, predicted, size):
    """Class-aware greedy IoU matching; coverage uses the actual image size."""
    import numpy as np
    unmatched = set(range(len(actual)))
    matches = []
    false_detections = []
    for j in sorted(range(len(predicted)), key=lambda j: -predicted[j]['confidence']):
        p = predicted[j]
        options = []
        for i in sorted(unmatched):
            if p['class'] != actual[i]['class']:
                continue
            a, b = actual[i]['box'], p['box']
            intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
            union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
            options.append((intersection/union if union else 0, i))
        best = max(options, default=(0, -1))
        if best[0] >= .5:
            unmatched.remove(best[1])
            matches.append({'prediction_index': j, 'target_index': best[1], 'iou': best[0]})
        else:
            false_detections.append(j)
    width, height = size
    mask = np.zeros((height, width), dtype=bool)
    for p in predicted:
        l, t, r, b = rectangle(size, p['box'], 6)
        mask[t:b+1, l:r+1] = True
    coverage = []
    for i, target in enumerate(actual):
        l, t, r, b = rectangle(size, target['box'])
        fraction = float(mask[t:b+1, l:r+1].mean())
        coverage.append({'target_index': i, 'fraction': fraction, 'covered_98': fraction >= .98})
    return {'tp': len(matches), 'fn': len(unmatched), 'fp': len(false_detections),
            'matches': matches, 'missed_target_indices': sorted(unmatched),
            'false_prediction_indices': false_detections, 'target_coverage': coverage,
            'covered': sum(c['covered_98'] for c in coverage)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--photos', type=Path, default=ROOT/'Foto_Nyata_Uji_YOLO26/real_photo_test')
    args = parser.parse_args()
    annotation_path = OUT/'annotations.json'
    records = json.loads(annotation_path.read_text(encoding='utf-8'))['images']
    assert len(records) == 6
    assert sum(len(r['actual']) for r in records) == 2
    metrics_path = ROOT/'evidence/metrics.json'
    benchmark = json.loads(metrics_path.read_text())
    images = []
    local = OUT/'local_outputs'
    local.mkdir(exist_ok=True)
    for row in records:
        p = args.photos/row['filename']
        if sha(p) != row['sha256']:
            raise ValueError(f'Photo differs from annotated input: {p}')
        with Image.open(p) as raw:
            im = clean_image(raw)
        assert im.size == (row['width'], row['height'])
        for target in row['actual']:
            l, t, r, b = target['box']
            assert 0 <= l < r <= im.width and 0 <= t < b <= im.height
        preview = im.copy()
        draw = ImageDraw.Draw(preview)
        for target in row['actual']:
            draw.rectangle(target['box'], outline='yellow', width=max(3, im.width//200))
        preview.thumbnail((1000, 1000))
        preview.save(local/(p.stem+'_ground_truth.jpg'))
        images.append(im)
    metadata = {'input_size': [224, 224], 'rect': False, 'device': 'cpu',
                'annotation_sha256': sha(annotation_path), 'synthetic_metrics_sha256': sha(metrics_path),
                'matching_iou': .5, 'coverage_threshold': .98, 'redaction_margin_pixels': 6,
                'notes': 'One target per class and four negatives. Raw/derived photos stay local. Null predictions mean not run, not zero detections.'}
    summary = {**metadata, 'models': {}}
    error = None
    try:
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(1)
    except ImportError as exc:
        error = f'{type(exc).__name__}: {exc}'
    for variant in ('n', 's'):
        checkpoint = ROOT/f'runs/{variant}/weights/best.pt'
        threshold = benchmark['models'][variant]['threshold']
        info = {'checkpoint': str(checkpoint.relative_to(ROOT)), 'checkpoint_sha256': sha(checkpoint),
                'confidence_threshold': threshold, 'status': 'blocked' if error else 'completed',
                'blocker': error}
        rows = []
        if not error:
            model = YOLO(checkpoint)
        for row, im in zip(records, images):
            result = {**row, 'status': info['status'], 'predicted': None,
                      'tp': None, 'fn': None, 'fp': None, 'covered': None,
                      'target_coverage': None, 'blocker': error}
            if not error:
                predictions = predict(model, im, threshold, 'cpu')
                result.update(predicted=predictions, **assess(row['actual'], predictions, im.size))
                prefix = local/f'{variant}_{Path(row["filename"]).stem}'
                annotate(im, predictions).save(str(prefix)+'_detections.jpg')
                redact(im, predictions).save(str(prefix)+'_redacted.png')
            rows.append(result)
        info['images_evaluated'] = 0 if error else len(rows)
        info['totals'] = {k: None if error else sum(r[k] for r in rows) for k in ('tp','fn','fp','covered')}
        summary['models'][variant] = info
        (OUT/f'results_{variant}.json').write_text(json.dumps({**metadata, **info, 'images': rows}, indent=2, ensure_ascii=False), encoding='utf-8')
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    return 2 if error else 0


if __name__ == '__main__':
    sys.exit(main())
