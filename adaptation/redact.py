"""Shared inference, preview and opaque redaction."""
from PIL import Image, ImageDraw, ImageOps

CLASS_NAMES = ("Label pengiriman", "Kartu identitas")


def clean_image(image):
    source = ImageOps.exif_transpose(image).convert("RGB")
    result = Image.new("RGB", source.size)
    result.paste(source)
    return result


def predict(model, image, confidence, device="cpu"):
    result = model.predict(image, imgsz=224, rect=False, conf=confidence, device=device,
                           verbose=False)[0]
    return [{"box": [round(float(x), 2) for x in box], "class": int(cls),
             "confidence": float(score)}
            for box, cls, score in zip(result.boxes.xyxy.tolist(),
                                       result.boxes.cls.tolist(), result.boxes.conf.tolist())]


def rectangle(source_size, coords, margin=0):
    width, height = source_size
    left, top, right, bottom = coords
    return (max(0, int(left-margin)), max(0, int(top-margin)),
            min(width-1, int(right+margin+.999)), min(height-1, int(bottom+margin+.999)))


def padded_margin(coords):
    left, top, right, bottom = coords
    return max(6, int(.10*max(right-left, bottom-top)+.5))


def redact(image, detections, margin=6):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    for item in detections:
        padding = padded_margin(item["box"]) if margin is None else margin
        draw.rectangle(rectangle(image.size, item["box"], padding), fill=(10, 14, 20))
    return result


def annotate(image, detections):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    for item in detections:
        left, top, right, bottom = rectangle(image.size, item["box"])
        caption = f'{CLASS_NAMES[item["class"]]} {item["confidence"]:.0%}'
        color = "#065bdb" if item["class"] == 0 else "#a12782"
        draw.rectangle((left, top, right, bottom), outline=color, width=4)
        y = max(0, top-16)
        draw.rectangle((left, y, left+draw.textlength(caption)+10, y+16), fill=color)
        draw.text((left+5, y+2), caption, fill="white")
    return result
