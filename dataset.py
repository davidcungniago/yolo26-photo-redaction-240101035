"""Generate reproducible scenes containing fictitious documents."""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

SIZE = 640
NAMES = ("label_pengiriman", "kartu_identitas")
FONTS = Path("/usr/share/fonts/truetype/dejavu")
COUNTS = {"train": 288, "val": 64, "test": 100, "demo": 12}
THEMES = [(158, 125, 94), (180, 184, 175), (80, 93, 101), (190, 163, 132),
          (126, 138, 116), (179, 167, 181), (110, 110, 126), (157, 150, 112)]


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(str(FONTS / name), size)
    except OSError:
        return ImageFont.load_default(size=size)


def barcode(draw, rng, x, y, w, h):
    for dx in range(0, w, 4):
        if rng.random() < .79:
            draw.rectangle((x + dx, y, x + dx + rng.randint(0, 2), y + h), fill="#233135")


def paper(kind, template, rng):
    if kind == 0:
        image = Image.new("RGBA", (360, 234), rng.choice(["#fff9ea", "#f2f5f7", "#e8eceb"]))
        draw = ImageDraw.Draw(image)
        band = ["#26373e", "#604e40", "#265b66", "#514760"][template % 4]
        draw.rectangle((0, 0, 360, 36), fill=band)
        draw.text((10, 7), ["KIRIMAN SIMULASI", "PAKET CONTOH", "BUKTI PENGIRIMAN",
                             "FORM PAKET UJI"][template % 4], font=font(19, True), fill="white")
        draw.line((10, 104, 348, 104), fill=band, width=2)
        draw.text((12, 45), f"Kepada: Tokoh Contoh {rng.randrange(999):03d}", font=font(15), fill=band)
        draw.text((12, 70), f"Jalur Fiktif {rng.randrange(999)}, Kota Simulasi", font=font(13), fill=band)
        draw.text((12, 110), "DATA FIKTIF   •   CONTOH", font=font(13, True), fill=band)
        bx = 14 + 9 * template
        barcode(draw, rng, bx, 141, 226, 42)
        draw.text((bx, 194), f"UJI-{rng.randrange(1000000):06d}", font=font(17), fill=band)
        return image
    if kind == 1:
        image = Image.new("RGBA", (340, 210))
        draw = ImageDraw.Draw(image)
        bg = ["#bbdce0", "#e2d5ae", "#d3d9ea", "#cee4ce", "#e8cfc6"][template % 5]
        draw.rounded_rectangle((0, 0, 339, 209), radius=12, fill=bg)
        draw.text((13, 10), ["KARTU ANGGOTA DEMO", "IDENTITAS CONTOH", "KARTU PESERTA UJI",
                             "KARTU KOMUNITAS FIKTIF"][template % 4], font=font(17, True), fill="#253744")
        draw.line((13, 42 + template, 326, 42 + template), fill="#4d7480", width=2)
        px = 240 if template % 2 else 17
        tx = 16 if px == 240 else 110
        draw.rounded_rectangle((px, 57, px + 78, 160), radius=4, fill="#e8e8dd")
        draw.ellipse((px + 24, 72, px + 54, 104), fill="#677780")
        draw.ellipse((px + 13, 109, px + 65, 149), fill="#677780")
        for i, line in enumerate(["Nama: Tokoh Contoh", f"ID: UJI-{rng.randrange(99999):05d}",
                                  "Alamat: Kota Simulasi", "KHUSUS SIMULASI"]):
            draw.text((tx, 62+i*26), line, font=font(12, i == 3), fill="#253744")
        return image
    image = Image.new("RGBA", (320, 205), rng.choice(["#f6eedf", "#e4eef1", "#e0d7c3", "#b5ccba"]))
    draw = ImageDraw.Draw(image)
    title = rng.choice(["DAFTAR BARANG", "KUPON DEMO", "BUKU CATATAN", "PETUNJUK PERAKITAN"])
    draw.text((16, 12), title, font=font(21, True), fill="#374752")
    for i in range(rng.randint(2, 6)):
        x = rng.randint(15, 50)
        draw.line((x, 60 + i*18, rng.randint(110, 302), 60 + i*18), fill="#85877f", width=2)
    if rng.random() < .5:
        barcode(draw, rng, 20, 151, 135, 27)
    return image


def scene(seed, split, index):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    template = {"train": index % 5, "val": 5 + index % 2, "test": 7 + index % 3,
                "demo": 10 + index % 2}[split]
    y, x = np.mgrid[:SIZE, :SIZE]
    rgb = np.array(rng.choice(THEMES))
    pattern = (np.sin((x * .8 + y * .45) / rng.uniform(5, 23)) * rng.uniform(2, 9)
               + (x / SIZE - .5) * rng.uniform(-65, 65) + nrng.normal(0, 3, (SIZE, SIZE)))
    base = Image.fromarray(np.clip(rgb + pattern[:, :, None], 0, 255).astype("uint8")).convert("RGBA")
    draw = ImageDraw.Draw(base)
    for _ in range(rng.randint(1, 4)):
        x0, y0 = rng.randint(-170, 500), rng.randint(-170, 500)
        x1, y1 = x0+rng.randint(140, 470), y0+rng.randint(120, 410)
        r = rng.randint(95, 184)
        fill = rng.choice([(r+25, r, r-22), (r, r+6, r+10), (r, r, r)])
        draw.rounded_rectangle((x0+7,y0+10,x1+7,y1+10),radius=12,fill="#555353")
        draw.rounded_rectangle((x0,y0,x1,y1),radius=10,fill=fill)
        if rng.random() < .65:
            draw.rectangle((x0+30,y0,x0+65,y1),fill=tuple(min(255,c+19) for c in fill))
    mode = ("normal", "normal", "miring", "kecil", "gelap", "tertutup", "tanpa_target")[index % 7]
    if index % 7 == 6 or (split == "train" and rng.random() < .08):
        kinds = []
    else:
        kinds = rng.choice([[0], [1], [0, 1], [0, 1]])
    items = [(2, rng.randint(55, 250)) for _ in range(rng.randint(1,3))]
    for kind in kinds:
        span = (46, 80) if mode == "kecil" else (105, 280)
        items.append((kind, rng.randint(*span)))
    boxes = []
    for kind, width in items:
        design = paper(kind, template, rng)
        height = int(width * design.height / design.width * rng.uniform(.81, 1.07))
        design = design.resize((width, height), Image.Resampling.LANCZOS)
        angle = rng.choice([-1,1])*rng.randint(30,75) if mode == "miring" else rng.randint(-26,26)
        design = design.rotate(angle, Image.Resampling.BICUBIC, expand=True)
        for _ in range(80):
            px = rng.randint(3, SIZE-design.width-3)
            py = rng.randint(3, SIZE-design.height-3)
            l,t,r,b = design.getbbox()
            box = (px+l, py+t, px+r, py+b)
            if all(box[2] < q[0] or q[2] < box[0] or box[3] < q[1] or q[3] < box[1] for _,q in boxes):
                break
        else:
            continue
        sh = Image.new("RGBA", design.size, (22,20,18,0))
        sh.putalpha(design.getchannel("A").point(lambda a: a//3).filter(ImageFilter.GaussianBlur(3)))
        base.alpha_composite(sh, (px+4, py+5))
        base.alpha_composite(design, (px, py))
        if kind != 2:
            boxes.append((kind, box))
            if mode == "tertutup":
                a,b,c,d = box
                draw = ImageDraw.Draw(base)
                draw.rounded_rectangle((a,b,a+(c-a)//4, b+(d-b)*2//3), radius=6,
                                       fill=rng.choice(["#645749","#888e98","#ba8b64"]))
    base = base.convert("RGB")
    if mode == "gelap":
        base = base.point(lambda p: int(p*.53))
    if mode in ("kecil", "gelap") or rng.random() < .15:
        base = base.filter(ImageFilter.GaussianBlur(rng.uniform(.25, 1.25)))
    return base, boxes, mode, template


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "manifest.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("image", "split", "seed", "template", "condition", "labels", "cards"))
        for split_id, (split, count) in enumerate(COUNTS.items()):
            for kind in ("images", "labels"):
                (root / kind / split).mkdir(parents=True, exist_ok=True)
            for i in range(count):
                seed = 240101035 + split_id * 100000 + i
                image, boxes, mode, template = scene(seed, split, i)
                stem = f"{split}_{i:03d}"
                image.save(root / "images" / split / f"{stem}.jpg", quality=90)
                labels = [f"{cls} {(a+c)/2/SIZE:.6f} {(b+d)/2/SIZE:.6f} {(c-a)/SIZE:.6f} {(d-b)/SIZE:.6f}"
                          for cls,(a,b,c,d) in boxes]
                (root / "labels" / split / f"{stem}.txt").write_text("\n".join(labels))
                writer.writerow((stem+".jpg",split,seed,template,mode,
                                 sum(cls==0 for cls,_ in boxes), sum(cls==1 for cls,_ in boxes)))
    (root / "dataset.yaml").write_text(f"train: images/train\nval: images/val\ntest: images/test\nnames: {list(NAMES)}\n")


if __name__ == "__main__":
    main()
