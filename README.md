# Wood Detection - Ahşap Nesne Tespiti

YOLOv8s modeli kullanılarak ahşap ve ahşap olmayan nesneleri birbirinden ayırt eden bir nesne tespit projesi.

## Proje Hakkında

Bu proje, BP-208 Mesleki Çözümleme II dersi kapsamında geliştirilmiştir. YOLOv8s derin öğrenme modeli ile ahşap (wood) ve ahşap olmayan (not_wood) nesneler tespit edilmektedir.

## Sonuçlar

| Metrik | Değer |
|--------|-------|
| mAP50 | %97.8 |
| Precision | %97.0 |
| Recall | %96.0 |

## Veri Seti

- 2 sınıf: `wood` ve `not_wood`
- 447 orijinal fotoğraf (247 wood + 200 not_wood)
- Augmentation ile 2000 fotoğrafa çıkarılmıştır
- Etiketleme: Roboflow platformu

## Kullanılan Teknolojiler

- Python 3.10
- YOLOv8s (Ultralytics)
- OpenCV
- Roboflow
- Anaconda

## Kurulum

```bash
conda create -n yolo_env python=3.10 -y
conda activate yolo_env
pip install ultralytics
pip install opencv-python
```

## Kullanım

### Model Eğitimi
```bash
python train.py
```

### Tahmin
```bash
python grslcikti.py
```

### Augmentation
```bash
python augment.py
```

## Dosya Yapısı

```
wood-detection/
├── train.py          # Model eğitim scripti
├── grslcikti.py        # Tahmin scripti
├── augment.py        # Veri artırma scripti
└── README.md
```

## Eğitim Parametreleri

- Model: YOLOv8s
- Epoch: 50
- Image Size: 224x224
- Batch Size: 16
- Optimizer: AdamW
- Pretrained: yolov8s.pt (COCO)

## Lisans

Bu proje Tokat Gaziosmanpaşa Üniversitesi Pazar MYO Bilgisayar Programcılığı Programı BP-208 dersi ödevi kapsamında Atakaan TURAN tarafından hazırlanmıştır.