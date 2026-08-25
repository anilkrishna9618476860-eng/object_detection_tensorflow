[🇬🇧 English](README.md) | 🇹🇷 Türkçe

# object_detection_tensorflow

TensorFlow ve YOLOv8 kullanılarak geliştirilen bir **Araç (Car) Nesne Tespiti** projesi. Görüntülerdeki arabaları tespit edip konumlandırmayı amaçlar. Proje; veri seti ön işleme, sınırlayıcı kutu (bounding box) formatı dönüşümü, model eğitimi, doğrulama ve daha önce görülmemiş görüntüler üzerinde test aşamalarını içerir. Derin öğrenme ve bilgisayarlı görü teknikleriyle yüksek tespit performansı elde edilmiştir.

## 📁 Proje İçeriği

- **`car-object-detection-study.ipynb`** — Veri setinin incelenmesinden model eğitimine, farklı YOLO sürümlerinin (YOLOv5, YOLOv8, YOLO11) hız/doğruluk karşılaştırmasına ve sonuç video derlemesine kadar tüm süreci adım adım anlatan çalışma defteri (notebook). Bu dosyaya dokunulmamıştır.
- **`train.py`** — Notebook'taki veri hazırlama ve eğitim adımlarını temel alan, tak-çalıştır (plug-and-play) mantığıyla çalışan bağımsız eğitim betiği: Pascal VOC CSV'sini YOLO formatına çevirir, train/val klasör yapısını ve `dataset.yaml` dosyasını oluşturur, ardından YOLOv8 modelini eğitir.
- **`predict.py`** — Notebook'taki tahmin (inference) ve görselleştirme adımlarını temel alan, komut satırından çalıştırılabilen bağımsız bir Python betiği. `ultralytics`, `matplotlib` ve isteğe bağlı olarak `roboflow` kullanır.

## 🗂️ Veri Seti

Proje, [Kaggle üzerindeki Car Object Detection veri setini](https://www.kaggle.com/datasets/sshikamaru/car-object-detection) kullanmaktadır:

- `train_solution_bounding_boxes (1).csv` — eğitim görüntülerindeki arabaların Pascal VOC formatında (`xmin, ymin, xmax, ymax`) koordinatları.
- `training_images/` — `vid_4_XXXXX.jpg` isimlendirmesiyle eğitim görüntüleri (Video 4).
- `testing_images/` — `vid_5_XXXXX.jpg` isimlendirmesiyle, modelin hiç görmediği test görüntüleri (Video 5).

Notebook, bu Pascal VOC koordinatlarını YOLO'nun beklediği normalize edilmiş `class_id x_center y_center width height` formatına çevirip veriyi `images/train`, `images/val`, `labels/train`, `labels/val` klasör yapısına ayırır ve bir `dataset.yaml` dosyası oluşturur.

## 🧠 Model

- Temel model: **YOLOv8n** (Nano) — hafif ve hızlı, transfer öğrenme ile eğitilmiştir.
- Notebook içinde ayrıca YOLOv5s, YOLOv8s, YOLO11s ve Faster R-CNN modelleriyle hız (FPS) karşılaştırması da yapılmıştır. Sonuç: eski nesil GPU'larda (Tesla T4 gibi) **YOLOv8** hem doğruluk hem hız açısından en dengeli seçenek olarak öne çıkmaktadır.

## ⚙️ Kurulum

```bash
pip install -r requirements.txt
```

## 🏋️ train.py Kullanımı

`train.py` tak-çalıştır mantığıyla çalışır: Kaggle veri seti klasörünü göstermeniz yeterli, veri hazırlama ve eğitim tek komutla başlar.

```bash
python train.py --data-root /kaggle/input/datasets/sshikamaru/car-object-detection/data
```

Ya da özel yollar ve hiperparametrelerle:

```bash
python train.py \
  --csv "data/train_solution_bounding_boxes (1).csv" \
  --images-dir data/training_images \
  --output-dir car_dataset \
  --model yolov8n.pt \
  --epochs 25 \
  --imgsz 640 \
  --batch 16
```

Eğitilen ağırlıklar varsayılan olarak `runs/car_detection/weights/best.pt` yoluna kaydedilir; doğrudan `predict.py --weights runs/car_detection/weights/best.pt` ile kullanılabilir.

### Önemli parametreler

| Parametre | Açıklama | Varsayılan |
|---|---|---|
| `--data-root` | Kaggle veri seti kök klasörü (CSV ve `training_images/` buradan türetilir) | — |
| `--csv` / `--images-dir` | CSV ve görüntü yollarını doğrudan belirtme (`--data-root` yerine) | — |
| `--output-dir` | YOLO images/labels yapısının ve `dataset.yaml`'ın oluşturulacağı klasör | `car_dataset` |
| `--val-size` | Doğrulama (validation) ayrım oranı | `0.2` |
| `--model` | İnce ayar (fine-tune) yapılacak temel YOLO modeli | `yolov8n.pt` |
| `--epochs` | Eğitim epoch sayısı | `25` |
| `--imgsz` | Eğitim görüntü boyutu | `640` |
| `--batch` | Batch boyutu | `16` |
| `--device` | GPU 0 için `0`, CPU için `cpu` (varsayılan: otomatik algılama) | otomatik |

## 🚀 predict.py Kullanımı

`predict.py`, eğitilmiş YOLO ağırlıklarıyla tahmin çalıştırır, sonuçları matplotlib ile görselleştirir, isteğe bağlı olarak Roboflow'dan veri seti indirir ve tahminleri bir mp4 videosunda birleştirebilir.

### Bir klasördeki görüntüler üzerinde tahmin çalıştırma

```bash
python predict.py --weights runs/car_detection/weights/best.pt --source data/testing_images --save-dir outputs
```

Bu komut, her görüntü için sınırlayıcı kutuları çizer, sonuçları `outputs/` klasörüne kaydeder ve tüm tahminleri tek bir `prediction_grid.png` ızgarasında birleştirir.

### Tek bir görüntü üzerinde tahmin ve ekranda gösterme

```bash
python predict.py --weights best.pt --source vid_5_26420.jpg --show
```

### Tahminleri video olarak birleştirme

```bash
python predict.py --weights best.pt --source data/testing_images --video outputs/car_tracking_output.mp4
```

### Roboflow'dan veri seti indirip üzerinde tahmin çalıştırma

Kaggle veri setine erişiminiz yoksa veya kendi Roboflow projenizi kullanmak isterseniz:

```bash
python predict.py --weights best.pt \
  --roboflow-api-key YOUR_KEY \
  --roboflow-workspace your-workspace \
  --roboflow-project car-object-detection \
  --roboflow-version 1
```

### Önemli parametreler

| Parametre | Açıklama | Varsayılan |
|---|---|---|
| `--weights` | Eğitilmiş model ağırlıkları (`.pt`) | `yolov8n.pt` |
| `--source` | Tek görüntü, klasör veya glob deseni | — |
| `--conf` | Güven eşiği | `0.25` |
| `--imgsz` | Çıkarım (inference) görüntü boyutu | `640` |
| `--save-dir` | Görselleştirmelerin kaydedileceği klasör | `outputs` |
| `--show` | Matplotlib penceresini ekranda gösterir | kapalı |
| `--video` | Tahminleri belirtilen yola mp4 olarak kaydeder | — |
| `--limit` | Sadece ilk N görüntüyü işler (hızlı test için) | — |

## 📊 Sonuçlar

25 epoch'luk YOLOv8n eğitiminde elde edilen doğrulama metrikleri:

- **Recall (Duyarlılık) = 0.973** — Modelin gerçek arabaların ~%97'sini bulabildiğini gösterir.
- **Precision (Kesinlik) = 0.572** — "Araba" dediği tahminlerin ~%57'sinin doğru olduğunu gösterir.

Küçük bir veri seti (559 etiket) ve 25 epoch için bu güçlü bir başlangıç noktasıdır; daha yüksek kesinlik için epoch sayısı artırılabilir veya daha büyük bir YOLO varyantı (`yolov8s`, `yolov8m`) kullanılabilir.

## 📄 Lisans

Bu proje [LICENSE](LICENSE) dosyasında belirtilen lisans ile sunulmaktadır.
