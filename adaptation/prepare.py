"""Split annotated sheets into source scenes, then augment training scenes only."""
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SIDE = 384
ROOT = Path("data")
BOXES = {
    "train_a": [[0,62,102,238,232],[0,365,91,548,235],[0,667,102,842,234],
                [1,33,384,269,532],[1,339,359,571,529],[1,634,382,870,531],
                [0,79,701,236,822],[1,343,693,560,837],[0,673,703,834,833]],
    "train_b": [[1,38,88,280,251],[1,346,98,579,249],[1,615,68,881,270],
                [0,65,419,236,517],[0,367,458,549,539],[0,675,410,816,522],
                [1,31,680,283,858],[0,348,689,551,842],[1,627,651,890,866]],
    "holdout": [[0,76,70,243,213],[0,434,67,503,156],[0,680,70,830,207],
                [1,49,393,263,523],[1,353,385,571,520],[1,641,393,875,543]],
}
VALIDATION = {"train_a": {1,4}, "train_b": {2,3}}


def save(image, split, name, cls=None, corners=None):
    dest = ROOT / "images" / split / f"{name}.jpg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(dest, quality=94)
    label = ROOT / "labels" / split / f"{name}.txt"
    label.parent.mkdir(parents=True, exist_ok=True)
    if corners is None:
        label.write_text("")
        return
    left, top = corners.min(axis=0).clip(0,SIDE)
    right, bottom = corners.max(axis=0).clip(0,SIDE)
    label.write_text(f"{cls} {(left+right)/(2*SIDE)} {(top+bottom)/(2*SIDE)} "
                     f"{(right-left)/SIDE} {(bottom-top)/SIDE}\n")


def augment(image, corners, rng, index):
    rotation = rng.uniform(-30,30)
    scale = rng.uniform(.37,.90) if index % 3 != 0 else rng.uniform(.82,1.08)
    affine = cv2.getRotationMatrix2D((SIDE/2,SIDE/2), rotation, scale)
    affine[1,:2] *= rng.uniform(.48,.78) if index%4==1 else rng.uniform(.83,1.1)
    center = affine @ np.array([SIDE/2,SIDE/2,1])
    affine[:,2] += np.array([SIDE/2-center[0]+rng.uniform(-55,55),
                              SIDE/2-center[1]+rng.uniform(-50,50)])
    pts = np.column_stack((corners,np.ones(4))) @ affine.T
    warped = cv2.warpAffine(image, affine, (SIDE,SIDE), borderMode=cv2.BORDER_REPLICATE)
    warped = np.clip(warped.astype(np.float32)*rng.uniform(.56,1.25)+rng.uniform(-7,14),
                     0,255).astype(np.uint8)
    if index % 4 == 0:
        warped = cv2.GaussianBlur(warped,(3,3),rng.uniform(.45,1.05))
    return warped,pts


def main():
    rng = random.Random(240101035)
    for sheet, rows in BOXES.items():
        im = Image.open(Path("sheets")/f"{sheet}.png").convert("RGB")
        thumb = im.resize((900,300*(len(rows)//3)))
        for i,(cls,l,t,r,b) in enumerate(rows):
            sx,sy=300*(i%3),300*(i//3)
            # Exclude thin grid seams; reuse these reference coordinates for labels.
            scene=np.array(thumb.crop((sx+2,sy+2,sx+298,sy+298)).resize((SIDE,SIDE)))
            corners=(np.array([[l,t],[r,t],[r,b],[l,b]])-np.array([sx+2,sy+2]))*SIDE/296
            split="test" if sheet=="holdout" else "val" if i in VALIDATION[sheet] else "train"
            name=f"{sheet}_{i+1:02d}"
            save(scene,split,name,cls,corners)
            if split=="train":
                for j in range(14):
                    view,pts=augment(scene,corners,rng,j)
                    save(view,split,f"{name}_aug{j:02d}",cls,pts)
                l0,t0=corners.min(axis=0).astype(int)
                r0,b0=corners.max(axis=0).astype(int)
                strips=[scene[:max(0,t0-4)],scene[min(SIDE,b0+4):],
                        scene[:,:max(0,l0-4)],scene[:,min(SIDE,r0+4):]]
                for j,strip in enumerate(sorted(strips,key=lambda v:v.size,reverse=True)[:2]):
                    if min(strip.shape[:2])>=35:
                        save(cv2.resize(strip,(SIDE,SIDE)),"train",f"{name}_negative{j}")
    old=Path("../data")
    original=sorted((old/"images/train").glob("*.jpg"))
    for src in rng.sample(original,48):
        dst=ROOT/"images/train"/f"baseline_{src.name}"
        shutil.copyfile(src,dst)
        shutil.copyfile(old/"labels/train"/(src.stem+".txt"),ROOT/"labels/train"/(dst.stem+".txt"))
    (ROOT/"dataset.yaml").write_text("train: images/train\nval: images/val\ntest: images/test\nnames: [label_pengiriman, kartu_identitas]\n")
    (ROOT/"source_boxes.json").write_text(json.dumps({"boxes":BOXES,"validation":{k:sorted(v) for k,v in VALIDATION.items()}},indent=2))


if __name__=="__main__":
    main()
