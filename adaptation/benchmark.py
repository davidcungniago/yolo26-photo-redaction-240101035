"""Compare both checkpoint stages at fixed input size and confidence."""
import json
import statistics
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO

from redact import clean_image, predict, redact, annotate, rectangle, padded_margin

CONF = .50
ROOT = Path("evidence")
# Manually read from the full-scene previews, before testing adapted weights.
REAL_BOXES = {
    "01_kartu_identitas.jpg": (1, (86/450,319/800,432/450,526/800)),
    "02_label_pengiriman.jpg": (0,(225/800,184/533,504/800,220/533)),
}


def intersects(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def size(box):
    return (box[2]-box[0])*(box[3]-box[1])


def metrics(image, target, detections, pad=False):
    if target is None:
        return {"tp":0,"fn":0,"fp":len(detections),"covered":0}
    kind, coords = target
    scores = []
    for prediction in detections:
        if prediction["class"] == kind:
            a = prediction["box"]
            overlap = intersects(a,coords)
            scores.append(overlap/(size(a)+size(coords)-overlap))
    tp = int(bool(scores) and max(scores)>=.50)
    l,t,r,b = rectangle(image.size,coords)
    plane = Image.new("L",(r-l+1,b-t+1),0)
    fill = ImageDraw.Draw(plane)
    for item in detections:
        margin=padded_margin(item["box"]) if pad else 6
        x1,y1,x2,y2 = rectangle(image.size,item["box"],margin)
        fill.rectangle((x1-l,y1-t,x2-l,y2-t), fill=255)
    coverage = plane.histogram()[255]/((r-l+1)*(b-t+1))
    return {"tp":tp,"fn":1-tp,"fp":len(detections)-tp,
            "covered":int(coverage>=.98),"coverage_fraction":coverage}


def generated():
    for path in sorted(Path("data/images/test").glob("*.jpg")):
        with Image.open(path) as source:
            image = clean_image(source)
        cls,x,y,w,h=map(float,(Path("data/labels/test")/f"{path.stem}.txt").read_text().split())
        yield path.name,image,(int(cls),((x-w/2)*image.width,(y-h/2)*image.height,
                                          (x+w/2)*image.width,(y+h/2)*image.height))


def real(archive):
    with ZipFile(archive) as z:
        for path in sorted(p for p in z.namelist() if p.endswith(".jpg")):
            name = Path(path).name
            with z.open(path) as file, Image.open(file) as source:
                image = clean_image(source)
            target=None
            if name in REAL_BOXES:
                cls, (l,t,r,b) = REAL_BOXES[name]
                target=(cls,(l*image.width,t*image.height,r*image.width,b*image.height))
            yield name,image,target


def main():
    torch.set_num_threads(1)
    archive=Path(sys.argv[1])
    ROOT.mkdir(exist_ok=True)
    output={"confidence":CONF,"input":224,"normalization":"same default redact.predict for all",
            "sets":{"generated_holdout": {},"real_pilot":{}}}
    for variant in ("n","s"):
        for stage in ("baseline","adapted"):
            path = f"../runs/{variant}/weights/best.pt" if stage=="baseline" else f"runs/{variant}/weights/best.pt"
            model = YOLO(path)
            tag=f"{stage}_{variant}"
            for domain,samples in (("generated_holdout",generated()),("real_pilot",real(archive))):
                items=[]
                for name,image,target in samples:
                    if not items:
                        for _ in range(4):
                            predict(model,image,CONF)
                    start=time.perf_counter()
                    detections=predict(model,image,CONF)
                    latency=(time.perf_counter()-start)*1000
                    item={"name":name,"target":target,"detections":detections,"latency_ms":latency,
                          **metrics(image,target,detections)}
                    item["padded_coverage"]=metrics(image,target,detections,pad=True).get("coverage_fraction")
                    items.append(item)
                    if stage=="adapted" and domain=="generated_holdout":
                        folder=ROOT/"generated_examples"/variant
                        folder.mkdir(parents=True,exist_ok=True)
                        annotate(image,detections).save(folder/(Path(name).stem+"_detected.jpg"))
                        redact(image,detections,margin=None).save(folder/(Path(name).stem+"_redacted.png"))
                output["sets"][domain][tag]={"count":len(items),
                    **{key:sum(row[key] for row in items) for key in ("tp","fn","fp","covered")},
                    "padded_covered":sum((row["padded_coverage"] or 0)>=.98 for row in items),
                    "mean_ms":statistics.mean(row["latency_ms"] for row in items),"images":items}
                print(domain,tag,{key:sum(row[key] for row in items) for key in ("tp","fn","fp","covered")},flush=True)
    (ROOT/"results.json").write_text(json.dumps(output,indent=2))


if __name__=="__main__":
    main()
