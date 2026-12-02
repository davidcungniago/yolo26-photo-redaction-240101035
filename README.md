# Periksa Foto

Proyek Machine Learning & Deep Learning oleh David Cungniago (240101035). Sisa 035 dibagi 7 adalah 0, sehingga tipe tugasnya Object Detection.

## Hasil eksperimen

Angka ini berasal dari `evidence/metrics.json` pada 100 citra uji sintetis dan 132 objek target. Precision dan recall memakai pencocokan kelas dengan IoU ≥ 0,5. Latensi rata-rata diukur pada CPU AMD EPYC 9V74, satu thread, dan dapat berbeda pada perangkat lain.

| Model | Ambang | Precision | Recall | mAP50 | mAP50–95 | TP / FN / FP | Target tertutup ≥98% | Rata-rata (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO26n | 0,5 | 0,6531 | 0,7273 | 0,8103 | 0,6582 | 96 / 36 / 51 | 88 / 132 | 19,13 |
| YOLO26s | 0,5 | 0,7170 | 0,8636 | 0,9164 | 0,7873 | 114 / 18 / 45 | 113 / 132 | 28,25 |

YOLO26s dipilih sebagai model default karena menutup lebih banyak target; aturan pemilihan selanjutnya mempertimbangkan FN dan latensi. Hasil ini berasal dari citra sintetis dan bukan pengujian foto kamera nyata.

Prototipe mendeteksi letak label pengiriman dan kartu identitas pada foto. Pengguna dapat meninjau rekomendasi, menambahkan kotak manual dengan menarik area pada foto, menghapus kotak, dan menyimpan PNG dengan penutup solid. Server lokal memproses foto di memori. Saat hasil otomatis kosong, antarmuka tetap meminta pengguna meninjau foto.

## Jalankan prototipe

Gunakan Python 3.12. Jalankan perintah dari direktori yang berisi README ini. Buat dan aktifkan virtual environment, misalnya `py -3.12 -m venv .venv` lalu `.\.venv\Scripts\Activate.ps1` di PowerShell, atau `python3.12 -m venv .venv` lalu `source .venv/bin/activate` di Linux/macOS. Konfigurasi pengujian memakai wheel CPU PyTorch 2.7.1 dan torchvision 0.22.1.

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python app.py
```

Buka http://127.0.0.1:8000 di browser. Pilih JPEG, PNG, atau WebP dengan ukuran sampai 12 MB dan resolusi sampai 20 MP. Sebagai contoh, gunakan file dalam `evidence/examples` yang berakhiran `demo_input.jpg`. Klik **Deteksi dokumen**, tinjau pratinjau, lalu klik **Simpan PNG**. Gunakan `python app.py --variant n` atau `--variant s` untuk memilih model lain.

## Reproduksi eksperimen

Bobot awal resmi dan kedua checkpoint terbaik disertakan langsung di repositori. Setelah clone, aplikasi menggunakan `runs/s/weights/best.pt` atau `runs/n/weights/best.pt` tanpa pelatihan atau unduhan checkpoint tambahan. Bobot awal pelatihan berada di `weights/yolo26n.pt` dan `weights/yolo26s.pt`. Verifikasi dengan `sha256sum -c SHA256SUMS.txt`, atau bandingkan hasil `Get-FileHash -Algorithm SHA256` dengan `SHA256SUMS.txt` di PowerShell.

Dataset berasal dari komposisi sintetis dengan label, kartu dan nilai fiktif yang dibuat menggunakan kode. Dataset dan manifest ikut disertakan. Untuk meregenerasi dataset pada direktori baru, jalankan `python dataset.py --root data-baru`. Skrip menggunakan DejaVu Sans pada lokasi standar Linux dan memakai font fallback jika tidak tersedia. Untuk reproduksi piksel yang sama dari platform lain, gunakan dataset yang disertakan.

Jalankan perintah berikut pada salinan terpisah: pelatihan menimpa checkpoint dan log, dan evaluasi menimpa bukti hasil sebelumnya.

```sh
python train.py n
python train.py s
python evaluate.py
```

Kedua model dilatih dengan ekstraktor fitur dan neck yang dibekukan, sementara head deteksi dioptimalkan melalui loss end-to-end Ultralytics pada input 224 × 224. Eksperimen memakai 18 epoch, batch 12, AdamW (LR 0,0015, weight decay 0,0005), dan seed 35. Checkpoint ditentukan dengan loss validasi minimum. Ambang inferensi dipilih dari validasi, kemudian kedua model diuji pada 100 citra yang sama. Latensi inferensi dipisah dari pembacaan berkas dan ekspor PNG. Skrip menyediakan `--device` untuk pelatihan alternatif, sedangkan pengukuran laporan memakai CPU.

- `data/manifest.csv` mencatat seed, templat, kondisi dan jumlah target setiap gambar.
- `runs/n` dan `runs/s` berisi konfigurasi, loss per epoch, dan checkpoint.
- `evidence/metrics.json` memuat hasil agregat, pemilihan ambang dan pemilihan model.
- `evidence/test_n.json` dan `evidence/test_s.json` menyimpan hasil prediksi setiap gambar uji, ground truth dan latensi.
- `evidence/examples` memuat input, hasil deteksi dan hasil redaksi untuk kasus berhasil, kasus gagal dan sampel demo.
- `python report.py` dapat membuat ulang laporan dengan ReportLab (instal terpisah) dan font DejaVu pada lokasi standar Linux. Skrip membaca angka langsung dari bukti evaluasi.

Eksperimen mengukur simulasi berbasis templat dengan split seed terpisah. Jika memakai foto sehari-hari, tinjau seluruh foto sebelum membagikannya. Hasil uji tidak mencakup semua jenis informasi pribadi atau kinerja pada foto kamera nyata.

Sumber model awal [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26) dan [rilis bobot resmi v8.4.0](https://github.com/ultralytics/assets/releases/tag/v8.4.0). Ketentuan lisensi Ultralytics berlaku atas model dan kode Ultralytics yang digunakan.
