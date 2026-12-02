# Periksa Foto — 2:40 assignment demonstration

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
