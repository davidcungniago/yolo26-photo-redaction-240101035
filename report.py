"""Render the six-page technical report from measured results."""
import csv
import json
import sys
import os
from collections import defaultdict
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("Laporan_YOLO26_Periksa_Foto.pdf")
DATA = json.loads(Path("evidence/metrics.json").read_text())
MODELS = DATA["models"]
CHOSEN = DATA["selected"]
SELECTED = MODELS[CHOSEN]
W, H = A4
NAVY = "#142642"
GREEN = "#137465"
GRAY = "#465870"
PAPER = "#f5f8fc"
LEFT, WIDTH = 50, W-100
font_dirs = [Path(os.environ.get("PERIKSA_FONT_DIR", "/usr/share/fonts/truetype/dejavu")),
             Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"]
for name, choices in [("Deja", ("DejaVuSans.ttf", "arial.ttf")),
                      ("DejaBold", ("DejaVuSans-Bold.ttf", "arialbd.ttf"))]:
    font_path = next((directory / filename for directory in font_dirs for filename in choices
                      if (directory / filename).is_file()), None)
    if font_path is None:
        raise SystemExit("Install DejaVu Sans or set PERIKSA_FONT_DIR to its font directory.")
    pdfmetrics.registerFont(TTFont(name, str(font_path)))
pdfmetrics.registerFontFamily("Deja", normal="Deja", bold="DejaBold")
p = canvas.Canvas(str(OUT), pagesize=A4)
p.setTitle("Deteksi Informasi Pribadi pada Foto dengan YOLO26")
p.setAuthor("David Cungniago")


def para(content, y, x=LEFT, width=WIDTH, size=10, lead=None, color=GRAY, bold=False):
    style = ParagraphStyle("body", fontName="DejaBold" if bold else "Deja", alignment=TA_LEFT,
                           fontSize=size, leading=lead or size*1.5, textColor=colors.HexColor(color))
    block = Paragraph(content, style)
    _, height = block.wrap(width, H)
    block.drawOn(p, x, y-height)
    return y-height


def heading(title, y):
    return para(title, y, size=15, color=NAVY, bold=True) - 9


def shell(page, section):
    p.setFillColor(colors.HexColor(PAPER))
    p.rect(0, H-82, W, 82, stroke=0, fill=1)
    para("MACHINE LEARNING &amp; DEEP LEARNING", H-32, size=8, color=GREEN, bold=True)
    para(section, H-46, size=17, color=NAVY, bold=True)
    p.setStrokeColor(colors.HexColor("#d5deea"))
    p.line(LEFT, 47, W-LEFT, 47)
    para("DAVID CUNGNIAGO  /  240101035", 34, size=7.5, color=GRAY)
    p.setFont("Deja", 8)
    p.setFillColor(colors.HexColor(GRAY))
    p.drawRightString(W-LEFT, 27, f"{page} / 6")


def table(rows, y, sizes, fs=8.5):
    matrix = []
    for index, row in enumerate(rows):
        matrix.append([Paragraph(str(value), ParagraphStyle("cell", fontName="DejaBold" if index == 0 else "Deja",
                     fontSize=fs, leading=fs+3, textColor=colors.white if index == 0 else colors.HexColor(NAVY)))
                       for value in row])
    t = Table(matrix, colWidths=sizes, hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor(NAVY)),
                           ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor(PAPER),colors.white]),
                           ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("TOPPADDING",(0,0),(-1,-1),9),
                           ("BOTTOMPADDING",(0,0),(-1,-1),9)]))
    _, height = t.wrap(WIDTH, H)
    t.drawOn(p, LEFT, y-height)
    return y-height


def pct(value):
    return f"{100*value:.1f}%"


def test_count(model):
    return model["tp"]+model["fn"]


shell(1, "Rumusan masalah")
y = para("Deteksi label pengiriman dan kartu identitas pada foto sebelum diunggah", 727,
         size=30, lead=39, color=NAVY, bold=True) - 17
y = para("Perbandingan YOLO26n dan YOLO26s untuk prototipe Periksa Foto", y, size=13, color=GREEN, bold=True) - 23
y = table([["Mahasiswa","NIM","Perhitungan","Tipe tugas"],
           ["David Cungniago","240101035","035 mod 7 = 0","Object Detection"]], y, [158,95,110,WIDTH-363]) - 27
y = heading("Konteks penggunaan", y)
y = para("Foto produk atau bukti penerimaan paket dapat memuat label pengiriman atau kartu identitas di latar. "
         "Pengguna yang bersiap membagikan foto perlu mengetahui area mana yang harus disamarkan. "
         "Periksa Foto menampilkan kotak, kelas dan skor keyakinan, lalu menyediakan penutupan solid "
         "dan penambahan area secara manual.", y) - 16
y = heading("Kriteria keberhasilan",y)
y = para("Pada evaluasi simulasi, target prototipe adalah menutup minimal 85% dokumen secara memadai "
         "dan memproses satu citra dalam rerata maksimal 300 ms. Satu dokumen dianggap tertutup memadai "
         "jika minimal 98% area kotak acuan tertutup. Kesalahan paling berdampak adalah dokumen terlewat "
         "atau bagian kotak acuan tersisa setelah redaksi.",y) - 16
y = heading("Ruang lingkup",y)
para("Dua kelas objek dengan evaluasi foto sintetis. Lokasi diprediksi pada tingkat dokumen; teks identitas, "
     "nomor telepon, dan alamat dalam objek tidak dibaca.", y)
p.showPage()

shell(2, "Dataset dan anotasi")
splits=defaultdict(list)
with Path("data/manifest.csv").open() as f:
    for r in csv.DictReader(f):
        splits[r["split"]].append(r)
y = para("Sumber data", 727, size=19, color=NAVY, bold=True) - 8
y = para("Dataset dibuat sendiri dengan Pillow dan NumPy. Label pengiriman dan kartu identitas menggunakan "
         "nama, alamat, dan kode fiktif. Latar, kardus, kupon, dan kertas pengalih juga dibuat dengan kode. "
         "Tidak digunakan foto dokumen asli atau data identitas pihak lain. Manifest mencatat nama citra, seed, "
         "kelompok templat, kondisi, dan jumlah tiap kelas.", y) - 16
rows=[["Subset","Citra","Label kirim","Kartu ID","Citra negatif","Templat"]]
for key, group in splits.items():
    rows.append([key, len(group), sum(int(r["labels"]) for r in group), sum(int(r["cards"]) for r in group),
                 sum(int(r["cards"])+int(r["labels"])==0 for r in group),
                 ", ".join(sorted({r["template"] for r in group},key=int))])
y = table(rows,y,[74,52,84,78,96,WIDTH-384]) - 19
y = heading("Ground truth dan pemisahan",y)
y = para("Generator menggunakan kotak sumbu-sejajar dari mask dokumen setelah resize dan rotasi. Pada skenario "
         "tertutup, kotak acuan dipertahankan agar evaluasi mencakup seluruh area dokumen. Koordinat disimpan dalam "
         "format YOLO (kelas, pusat x, pusat y, lebar, tinggi) yang dinormalisasi terhadap ukuran citra 640 x 640. "
         "Foto negatif memakai berkas label kosong. Seed dan kombinasi templat dipisah per subset; seluruh subset "
         "tetap berbagi generator dan aset dasar.",y) - 18
y = heading("Kondisi uji",y)
y = para("Citra normal, rotasi, dokumen kecil, cahaya gelap, tertutup sebagian, dan foto tanpa target. "
         "Subset demo terpisah dari set latih, validasi, serta uji. Pengukuran ini belum mencakup foto kamera "
         "nyata, ragam dokumen dunia nyata, atau pantulan dan distorsi perspektif yang kompleks.",y)
p.showPage()

shell(3, "Rancangan eksperimen")
y = heading("Pelatihan kedua varian", 727)
y = para("Bobot deteksi COCO resmi <b>yolo26n.pt</b> dan <b>yolo26s.pt</b> [2, 3] diadaptasi ke dua kelas. "
         "Ekstraktor fitur dan neck dibekukan; kedua cabang head deteksi dilatih dengan loss end-to-end "
         "Ultralytics. Fitur disimpan sementara sebelum pelatihan head agar komputasi CPU lebih efisien. "
         "Kedua varian memakai split, preprocessing, jadwal dan seed yang sama.",y) - 16
y = table([["Komponen","Konfigurasi"],
           ["Input dan batch","224 x 224 piksel, batch 12 saat pelatihan"],
           ["Pengoptimal","AdamW, LR 0,0015, weight decay 0,0005"],
           ["Durasi dan seed","18 epoch, seed 35, bobot terbaik menurut loss validasi"],
           ["Lingkungan", f"CPU {DATA['device']}; PyTorch {DATA['torch']}; Ultralytics {DATA['ultralytics']}"]],
          y,[146,WIDTH-146]) - 20
y = heading("Evaluasi dan penetapan ambang",y)
y = para("Ambang confidence dipilih pada set validasi. Dari kandidat 0,10 sampai 0,50, dipilih recall terbesar "
         "dengan precision minimal 90%; jika seluruh kandidat gagal, digunakan F1 terbesar. Untuk hitung TP, FP dan "
         "FN, prediksi dicocokkan satu ke satu dengan kelas sama dan IoU minimal 0,50. Box mAP50-95 memakai "
         "validator Ultralytics pada 100 citra uji yang sama, dengan ambang awal 0,001 [2]. Pada validasi, kedua model memakai opsi F1 karena tidak ada kandidat yang mencapai precision 90%.",y) - 16
para("Latensi diambil dengan batch satu, satu thread CPU, setelah 10 pemanasan per model. Timer mencakup "
     "praproses internal model, forward pass, pascaproses dan pengambilan kotak. Pembacaan berkas, koreksi "
     "orientasi, penggambaran kotak, penyamaran dan penyimpanan foto berada di luar timer.", y)
p.showPage()

shell(4, "Hasil pengujian")
y = heading("Perbandingan pada 100 citra uji", 727)
compare=[
    ("Box mAP50-95", lambda m:pct(m["box_map5095"])),
    ("Box mAP50", lambda m:pct(m["box_map50"])),
    ("Box mAP50-95 label / kartu",lambda m:" / ".join(map(pct,m["per_class_map"]))),
    ("Ambang confidence",lambda m:f'{m["threshold"]:.2f}'),
    ("Precision / Recall",lambda m:f'{pct(m["precision"])} / {pct(m["recall"])}'),
    ("TP / FP / FN (IoU 0,50)",lambda m:f'{m["tp"]} / {m["fp"]} / {m["fn"]}'),
    ("Tertutup ≥98% dari kotak acuan",lambda m:f'{m["covered"]}/{test_count(m)} ({pct(m["covered"]/test_count(m))})'),
    ("Latensi rerata / P95 (ms)",lambda m:f'{m["mean_ms"]:.1f} / {m["p95_ms"]:.1f}'),
]
y = table([["Ukuran","YOLO26n","YOLO26s"]]+[[label,*[fmt(MODELS[v]) for v in ("n","s")]]
                 for label,fmt in compare], y,[246,124,WIDTH-370]) - 22
y = heading("Dokumen yang terlewat dan redaksi menurut kondisi",y)
conditions = SELECTED["by_condition"]
rows=[["Kondisi","Target","FN n / s","Tertutup n / s"]]
for name in sorted(conditions):
    a,b = [MODELS[v]["by_condition"][name] for v in ("n","s")]
    rows.append([name.replace("_"," ").capitalize(),a["tp"]+a["fn"],f'{a["fn"]} / {b["fn"]}',
                 f'{a["covered"]} / {b["covered"]}'])
y = table(rows,y,[158,74,123,WIDTH-355]) - 12
para("Hitungan tertutup menilai piksel kotak acuan yang tertutup oleh gabungan blok solid otomatis. "
     "Skor ini dapat dipengaruhi prediksi kotak yang terlalu lebar; precision dan contoh visual tetap diperlukan.",y,size=8)
p.showPage()

shell(5, "Analisis kesalahan")
para("Garis putus-putus: kotak acuan. Garis solid: prediksi model.", 747, size=8, color=GRAY)
groups = [("sukses_1","Berhasil 1"), ("sukses_2","Berhasil 2"),
          ("gagal_1","Gagal 1"), ("gagal_2","Gagal 2")]
for index, (key, title) in enumerate(groups):
    row = SELECTED["examples"][key]
    tx = LEFT+(index%2)*255
    ty = 727-(index//2)*317
    para(f'{title}  /  {Path(row["path"]).stem}', ty, x=tx,width=238,size=11,color=NAVY,bold=True)
    base = Path(f"evidence/examples/{CHOSEN}_{key}")
    p.drawImage(str(base)+"_deteksi.jpg", tx,ty-222,width=200,height=200)
    p.saveState()
    p.setStrokeColor(colors.HexColor("#faf39d"))
    p.setDash(3, 3)
    p.setLineWidth(1.3)
    for target in row["actual"]:
        l,t,r,b = target["box"]
        p.rect(tx+l*200/640, ty-22-b*200/640, (r-l)*200/640, (b-t)*200/640, stroke=1, fill=0)
    p.restoreState()
    condition = next(r["condition"] for r in json.loads(Path(f"evidence/test_{CHOSEN}.json").read_text())
                     if r["path"] == row["path"])
    if row["fn"]:
        diagnosis = {"kecil":"Ukuran relatif kecil mengurangi detail, khususnya setelah resize model.",
                     "gelap":"Kontras lebih rendah dapat mengaburkan ciri visual dokumen.",
                     "miring":"Rotasi yang besar dapat mengubah ciri dokumen yang dikenali head.",
                     "tertutup":"Bagian dokumen yang tertutup mengurangi petunjuk bentuk dan tulisan."}
        note = diagnosis.get(condition,"Tampilan target dan kertas pengalih saling menyerupai.")
        note += " Dokumen yang terlewat perlu ditandai pengguna."
    elif row["fp"]:
        note = "Tampilan kertas pengalih bisa menyerupai dokumen. Kotak tambahan dapat menutupi bagian foto yang ingin dibagikan."
    elif row["covered"] < len(row["actual"]):
        note = "Deteksi melampaui IoU minimum, tetapi kotak prediksi menyisakan sebagian area dokumen."
    else:
        note = "Kelas dan lokasi sesuai acuan. Blok otomatis menutup kotak acuan secara memadai."
    para(f'Kondisi {condition.replace("_"," ")}. TP {row["tp"]}, FP {row["fp"]}, FN {row["fn"]}. '
         f'{note}',ty-234,x=tx,width=233,size=8.5)
p.showPage()

shell(6, "Kesimpulan dan prototipe")
y = heading(f"Model yang dipilih: YOLO26{CHOSEN}", 727)
other = MODELS["s" if CHOSEN == "n" else "n"]
passed = SELECTED["covered"]/test_count(SELECTED) >= .85 and SELECTED["mean_ms"] <= 300
y = para(f'YOLO26{CHOSEN} menutup {SELECTED["covered"]} dari {test_count(SELECTED)} dokumen '
         f'({pct(SELECTED["covered"]/test_count(SELECTED))}), dengan box mAP50-95 {pct(SELECTED["box_map5095"])} '
         f'dan latensi rerata {SELECTED["mean_ms"]:.1f} ms. Varian lain menutup {other["covered"]} dokumen '
         f'dengan latensi {other["mean_ms"]:.1f} ms. Pemilihan memprioritaskan jumlah dokumen tertutup, '
         f'kemudian FN lebih sedikit dan waktu inferensi. Target gabungan {"tercapai" if passed else "belum tercapai"} '
         f'pada set uji sintetis.',y) - 19
y = heading("Prototipe dan pemakaian",y)
y = para("Pengguna membuka foto di aplikasi lokal, menjalankan inferensi, meninjau area yang disarankan, "
         "menambahkan area yang terlewat atau menghapus kotak keliru, lalu menyimpan PNG dengan penutup solid. "
         "Koreksi manual berfungsi sebagai kontrol pengguna. Evaluasi angka pada laporan hanya menghitung "
         "hasil otomatis, sebelum koreksi pengguna.",y) - 18
y = heading("Batas pengujian",y)
y = para("Generalisasi ke foto sungguhan perlu diukur dengan foto peranti dan templat yang berbeda, "
         "misalnya cetakan identitas fiktif dan paket fisik yang dipotret pada sesi terpisah. "
         "Ukuran cakupan adalah proksi berbasis kotak dan tidak mengukur apakah teks yang tampil masih bisa dibaca. "
         "Aplikasi perlu diperiksa oleh pengguna sebelum foto dibagikan.",y) - 18
y = heading("Referensi",y)
y = para("[1] Panduan tugas Machine Learning &amp; Deep Learning, <i>Proyek Computer Vision dengan YOLO26</i>.",y,size=9)-6
y = para('[2] Ultralytics, <i>Object Detection</i>. <link href="https://docs.ultralytics.com/tasks/detect" color="#137465">docs.ultralytics.com/tasks/detect</link>.',y,size=9)-6
para('[3] Ultralytics, <i>YOLO26</i>. <link href="https://docs.ultralytics.com/models/yolo26" color="#137465">docs.ultralytics.com/models/yolo26</link>.',y,size=9)
p.showPage()
p.save()
