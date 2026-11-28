# İHA Küçük Nesne Algılama, Çoklu Nesne Takibi, Hareket Analizi

Yüksek irtifa ve eğik açılı İHA (UAV) görüntülerinde küçük ölçekli hedeflerin (araç, yaya, motosiklet, otobüs vb.) gerçek zamanlı tespiti, çoklu nesne takibi (MOT), ölçek-normalize kinematik hız/yörünge kestirimi ve **TensorRT FP16** donanım hızlandırması için geliştirilmiş uçtan uca bilgisayarlı görü boru hattıdır.

---

## Sistem Mimarisi

```text
Video Kareleri (UAV Video Stream)
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│ Adaptif Çıkarım Yöneticisi (Adaptive Inference Router)    │
│  ├─ Medyan Hedef Alanı < Eşik  ──► SAHI (Dilimli Çıkarım) │
│  └─ Medyan Hedef Alanı ≥ Eşik  ──► Full-Frame (Tek Geçiş) │
└──────────────────────────────────────────────────────────┘
       │
       ▼
  YOLO26s (TensorRT FP16 Engine / PyTorch FP32)
       │
       ▼
  ByteTrack (Kalman Filtresi + İki Aşamalı Veri İlişkilendirme)
       │
       ▼
  Hareket Analizi (Yörünge İzi & Ölçek-Normalize Hız Vektörü [L/s])
```

---

## Öne Çıkan Özellikler

* **Küçük Hedef Tespiti ve Dilim Birleştirme (SAHI + NMM/IoS):** VisDrone2019 hava görüntüleri üzerinde eğitilen **YOLO26s** modeli, `512x512` (%20 örtüşmeli) SAHI dilimleme mimarisiyle entegre edilmiştir. Aynı hedef üzerindeki çoklu sınıf çakışmaları (`car` / `van`) ise **Class-Agnostic NMS** ile giderilir.
* **Adaptif Ölçek Yönetimi:** İHA alçalma veya yakınlaşma (zoom-in) senaryolarında sahnedeki hedeflerin medyan piksel alanı belirlenen eşiği aştığında sistem otomatik olarak dilimli çıkarımdan tek geçişli (`Full-Frame`) çıkarıma geçerek işlem yükünü düşürür.
* **Ölçek-Normalize Kinematik Hız ve Yörünge Kestirimi:** Kamera irtifa ve perspektif değişimlerinden bağımsız hareket analizi için piksel yer değiştirmesi hedef sınırlayıcı kutusunun köşegen uzunluğuna ($d = \sqrt{w^2 + h^2}$) normalize edilerek gövde boyu/saniye ($\text{L/s}$) cinsinden hesaplanır. Hem yön vektörü okları hem de yörünge izleri hedef ölçeğiyle orantılı çizilir; durağan hedefler hız eşiği ile filtrelenir.
* **TensorRT FP16 Donanım Hızlandırması:** Model, ONNX ve NVIDIA ModelOpt AutoCast üzerinden **TensorRT FP16** motoruna (`.engine`) derlenerek uçtan uca boru hattı gecikmesinde **2.34x** hızlanma sağlanmıştır.

---

## Performans ve Donanım Hızlandırma Benchmark

**Donanım:** NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM) | **Konfigürasyon:** SAHI (`512x512`, %20 overlap) + ByteTrack (300 kare ortalaması)

| Model / Hassasiyet | Ortalama Gecikme (`ms/frame`) | Uçtan Uca Hız (`FPS`) | Hızlanma |
| :--- | :---: | :---: | :---: |
| PyTorch FP32 (`best.pt`) | 237.4 ms | 4.21 FPS | 1.00x |
| **TensorRT FP16 (`best.engine`)** | **101.4 ms** | **9.87 FPS** | **2.34x** |

---

## Proje Yapısı

```text
uav_object_detection/
|── models/
│   ├── trained_yolo26s.pt # VisDrone veri seti ile eğitilmiş YOLO modeli
├── src/
│   ├── __init__.py        # Paket tanımlayıcı
│   ├── converter.py       # SAHI -> Supervision Detections dönüştürücü
│   └── kinematics.py      # Yörünge hafızası ve ölçek-normalize hız/vektör hesabı
├── inference.py           # Ana CLI çıkarım, takip ve görselleştirme betiği
├── export_trt.py          # PyTorch (.pt) -> TensorRT FP16 (.engine) derleme betiği
├── requirements.txt       # Python paket bağımlılıkları
└── README.md              # Proje dokümantasyonu
```

---

## Kurulum ve Kullanım

### 1. Ortam Kurulumu

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. TensorRT FP16 Motoru Oluşturma (Opsiyonel / Önerilen)

Mevcut GPU mimarinize özel FP16 `.engine` dosyasını derlemek için:

```bash
python export_trt.py --weights models/best.pt --imgsz 512 --workspace 4
```

### 3. Video Üzerinde Çıkarım ve Takip Çalıştırma

```bash
# TensorRT FP16 motoru ile çalıştırma:
python inference.py --weights models/best.engine --source drone_sample.mp4 --output out.mp4

# PyTorch (.pt) ağırlıkları ve özel eşik parametreleri ile çalıştırma:
python inference.py --weights models/best.pt --source drone_sample.mp4 --conf 0.25 --slice-size 512 --area-thresh 5000
```
