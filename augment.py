import os
import cv2
import random
import numpy as np

TARGET = 1000
IMG_SIZE = (224, 224)



def rotate(img):
    angle = random.randint(-30, 30)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(img, M, (w, h))

def flip(img):
    return cv2.flip(img, random.choice([0, 1]))

def zoom(img):
    h, w = img.shape[:2]
    zoom_factor = random.uniform(1.05, 1.2)
    new_w, new_h = int(w * zoom_factor), int(h * zoom_factor)
    resized = cv2.resize(img, (new_w, new_h))
    x_start = (new_w - w) // 2
    y_start = (new_h - h) // 2
    return resized[y_start:y_start + h, x_start:x_start + w]

def brightness(img):
    value = random.randint(-50, 50)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] + value, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

def noise(img):
    gauss = np.random.normal(0, 10, img.shape).astype(np.int32)
    return np.clip(img.astype(np.int32) + gauss, 0, 255).astype(np.uint8)

def contrast(img):
    alpha = random.uniform(0.7, 1.3)
    return np.clip(img.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

AUGMENTS = [rotate, flip, zoom, brightness, noise, contrast]

def apply_random_augments(img):
    secilen = random.sample(AUGMENTS, k=random.randint(2, 4))
    for aug in secilen:
        try:
            img = aug(img)
        except:
            pass
    return img



folders = [
    "DS/Train/wood",
    "DS/Train/not_wood",
]

for folder in folders:
    print(f"\n İşleniyor: {folder}")

    images = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".png", ".jpeg"))
    ]

    if not images:
        print(f" '{folder}' klasöründe fotoğraf bulunamadı!")
        continue

    print(f"  {len(images)} kaynak fotoğraf bulundu. Hedef: {TARGET} adet...")

    count = 0
    errors = 0
    class_name = os.path.basename(folder)

    while count < TARGET:
        file = random.choice(images)
        path = os.path.join(folder, file)

        img = cv2.imread(path)
        if img is None:
            errors += 1
            if errors > 20:
                print(f" Çok fazla okuma hatası!")
                break
            continue

        img = cv2.resize(img, IMG_SIZE)
        img = apply_random_augments(img)

        out_path = os.path.join(folder, f"{class_name}_{count:04d}.jpg")
        cv2.imwrite(out_path, img)

        count += 1
        if count % 100 == 0:
            print(f"   {count}/{TARGET} tamamlandı...")

    print(f"  ✅ {count} fotoğraf → {folder}")

print("\n Tamamlandı!")
print("DS/Train/wood     → 1000 fotoğraf")
print("DS/Train/not_wood → 1000 fotoğraf")