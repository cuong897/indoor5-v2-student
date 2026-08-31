# Phát hiện đối tượng — Indoor5 (5 lớp)

Bộ phát hiện đối tượng **anchor-free** tự cài đặt bằng PyTorch cho 5 lớp:
`bottle`, `cup`, `chair`, `laptop`, `backpack`.

Không dùng bộ phát hiện dựng sẵn nào (YOLOv5/v8, Detectron2, MMDetection,
`torchvision.models.detection`). Phần gán nhãn mục tiêu, hàm mất mát, giải mã hộp bao
và NMS đều được tự triển khai. `torchvision` chỉ dùng để lấy backbone ResNet đã
huấn luyện trước trên ImageNet.

Kết quả trên tập kiểm định: **mAP@0.5 = 0.576**.

---

## 1. Cài đặt môi trường

```bash
pip install -r requirements.txt
```

Đã kiểm chứng trên Python 3.11 với `torch 2.7.1` + `torchvision 0.22.1` (CUDA 12.6).
Huấn luyện cần một GPU hỗ trợ CUDA; suy luận chạy được trên CPU nhưng chậm hơn nhiều.

`predict.py` chỉ import `torch`, `torchvision`, `opencv`, `numpy`, `tqdm` và thư viện
chuẩn của Python — `albumentations` chỉ cần khi huấn luyện. Việc tải trọng số cũng dùng
`urllib` của thư viện chuẩn thay vì `requests` hay `gdown`, nên đường suy luận không phụ
thuộc vào bất kỳ gói nào phải cài thêm.

---

## 2. Cấu trúc thư mục

```text
<my_submission>/
├── models/                  # nơi lưu best.pth / last.pth (không nộp kèm trọng số)
├── utils/
│   ├── __init__.py
│   ├── backbone.py          # ResNet-50 (C2–C5) + PANet
│   ├── detector.py          # head decoupled + SimpleDetector
│   ├── dataset.py           # Dataset, mosaic 4 ảnh, cache JPEG
│   ├── augmentations.py     # augmentation (không resize)
│   ├── preprocess.py        # letterbox, dùng chung train và inference
│   ├── losses.py            # TaskAlignedAssigner + Varifocal + CIoU
│   ├── nms.py               # giải mã, NMS theo lớp, Weighted Box Fusion
│   └── misc.py              # hằng số, anchor, IoU
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

Thư mục `public/` (ảnh và nhãn) không nộp kèm; đặt nó ngang hàng với `train.py`.

---

## 3. Cách huấn luyện

```bash
python train.py \
    --train_data ./public/annotations/train.json \
    --val_data ./public/annotations/val.json \
    --image_dir ./public/train/images \
    --val_image_dir ./public/val/images \
    --checkpoint_dir ./models/
```

Lệnh trên chạy được với toàn bộ giá trị mặc định và lưu trọng số tốt nhất theo mAP@0.5
trên tập kiểm định vào `./models/best.pth`. Nếu file đó đã tồn tại, nó được đổi tên thành
`best.prev-<thời-gian>.pth` chứ không bị ghi đè.

Cấu hình đã dùng để tạo ra trọng số hiện tại (thêm `--cache_ram` nếu đủ RAM):

```bash
python train.py \
    --train_data ./public/annotations/train.json \
    --val_data ./public/annotations/val.json \
    --image_dir ./public/train/images \
    --val_image_dir ./public/val/images \
    --checkpoint_dir ./models/ \
    --epochs 100 --batch_size 16 --img_size 640 \
    --num_workers 8 --cache_ram --val_interval 2
```

Một số tham số đáng chú ý:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--backbone` | `resnet50` | `resnet34` / `resnet50` / `resnet101` |
| `--levels` | `p3` | `p3` = P3–P5 (stride 8/16/32); `p2` thêm stride 4 |
| `--img_size` | 640 | Kích thước cạnh sau letterbox |
| `--mosaic_prob` | 0.5 | Tỉ lệ mẫu được dựng bằng mosaic 4 ảnh |
| `--close_mosaic_epochs` | 20 | Tắt mosaic ở N epoch cuối |
| `--cutout_prob` | 0.0 | Random erasing có nhận biết bbox, mặc định tắt |
| `--no_multi_scale` | tắt | Tắt dao động kích thước đầu vào ±25% mỗi iteration |
| `--cache_ram` | tắt | Giữ bytes JPEG trong RAM thay vì đọc đĩa mỗi lần |
| `--resume` | tắt | Khôi phục model + optimizer + EMA từ `last.pth` |

---

## 4. Cách chạy suy luận

```bash
python predict.py \
  --image_dir /path/to/images \
  --output predictions.json
```

Mọi ảnh trong thư mục đều có một entry trong `predictions.json`, kể cả ảnh không phát hiện
được đối tượng nào (`"boxes": []`). Toạ độ hộp bao được trả về theo **pixel của ảnh gốc**.

Lệnh trên mặc định bật test-time augmentation: mỗi ảnh được chấm ở 5 tỉ lệ kèm bản lật
ngang (10 lượt), rồi hợp nhất bằng Weighted Box Fusion. Trọng số không đổi, chỉ là nhìn
ảnh nhiều lần rồi lấy đồng thuận. Trên 1500 ảnh kiểm định việc này mất khoảng 17 phút
trên RTX 4060 Laptop (8 GB), với đỉnh bộ nhớ GPU khoảng 2,8 GB.

Nếu GPU có nhiều bộ nhớ hơn, tăng `--batch_size` có thể nhanh hơn nữa; mặc định để 8 vì
ở tỉ lệ TTA lớn nhất (960px) batch 16 cần ~5,4 GB và không vừa trên card 6 GB.

Muốn chạy nhanh hơn với một lượt duy nhất:

```bash
python predict.py --image_dir /path/to/images --output predictions.json --no_tta
```

Các tham số suy luận:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--conf_thresh` | 0.01 | Ngưỡng độ tin cậy tối thiểu |
| `--nms_thresh` | 0.45 | Ngưỡng IoU khử trùng lặp trong một lượt |
| `--fuse_iou` | 0.60 | Ngưỡng IoU gom cụm giữa các lượt TTA |
| `--agree_power` | 0.75 | Số mũ của hệ số đồng thuận trong WBF |
| `--tta_scales` | `1.0,0.6,0.8,1.25,1.5` | Các tỉ lệ dùng cho TTA |
| `--max_detections` | 100 | Số hộp tối đa mỗi ảnh |
| `--no_tta` | tắt | Chỉ chấm một lượt |

---

## 5. Vị trí và cơ chế tự động tải trọng số

- **Vị trí**: `./models/best.pth`
- **URL**: `https://github.com/cuong897/indoor5-detector/releases/download/v1.0/best.pth`

URL được đặt trong hằng số `MODEL_URL` ở đầu `predict.py`, có thể ghi đè bằng
`--model_url` hoặc biến môi trường `MODEL_URL`.

Khi `./models/best.pth` chưa tồn tại, `predict.py` tự tải nó về bằng
`urllib.request` — **thư viện chuẩn của Python**, không dùng `gdown` hay `requests`,
để không phụ thuộc vào thư viện bên thứ ba khi suy luận. File được ghi ra file tạm
trước, rồi thay thế bằng `os.replace` nên không để lại file hỏng nếu tải dở dang.

Trước khi thay thế, file tải về được kiểm tra 4 byte đầu có đúng là `PK\x03\x04`
(định dạng `torch.save`) hay không. Nếu URL trả về một trang HTML thay vì file — lỗi
thường gặp với link chia sẻ Google Drive cho file lớn — script báo lỗi rõ ràng thay vì
để `torch.load` sập với thông báo khó hiểu.

URL trên là một GitHub Release asset công khai, trả thẳng nội dung nhị phân, không cần
xác thực. GitHub trả về mã 302 chuyển hướng và `urllib.request` tự đi theo.

**Nếu môi trường chạy không có kết nối Internet**, tải file về thủ công rồi đặt vào đúng
`models/best.pth` — `predict.py` thấy file đã tồn tại thì bỏ qua bước tải:

```bash
mkdir -p models
curl -L -o models/best.pth \
  https://github.com/cuong897/indoor5-detector/releases/download/v1.0/best.pth
```

Hoặc trỏ thẳng tới một bản đã có ở nơi khác:

```bash
python predict.py --image_dir /path/to/images --output predictions.json \
  --model_path /duong/dan/toi/best.pth
```

---

## 6. Đánh giá

```bash
python public/tools/evaluate_predictions.py \
  --ground_truth public/annotations/val.json \
  --predictions predictions.json \
  --output val_score.json
```

---

## 7. Thiết kế

**Kiến trúc.** ResNet-50 (trọng số ImageNet) trích xuất C2–C5, đưa qua PANet 256 kênh
(nhánh top-down của FPN cộng thêm nhánh bottom-up), rồi tới một head decoupled dùng chung
cho mọi tầng: hai nhánh riêng cho phân lớp và hồi quy, mỗi nhánh 2 lớp Conv3×3 + GroupNorm
+ SiLU. Head dùng GroupNorm chứ không BatchNorm vì nó chạy trên nhiều tầng có thống kê
kích hoạt rất khác nhau.

**Anchor-free.** Mỗi ô lưới hồi quy bốn khoảng cách `(l, t, r, b)` từ tâm ô tới bốn cạnh
hộp thay vì dự đoán `(x, y, w, h)` so với anchor. Không có anchor box, không phải chọn
kích thước hay tỉ lệ định trước. Đầu ra đi qua `exp()` để khoảng cách luôn dương.

**Gán nhãn.** Task-Aligned Assigner: với mỗi hộp nhãn, chọn top-k = 10 ô mà mô hình đang
dự đoán khớp nhất, đo bằng `(điểm phân lớp)^0.5 × IoU^6`. Cách này thay cho việc chia
tầng theo kích thước hộp bằng ngưỡng cố định. Hộp nhỏ hơn một ô lưới không chứa tâm ô nào
nên được cấp riêng ô gần nhất ở tầng mịn nhất.

**Hàm mất mát.** Varifocal Loss cho phân lớp và CIoU cho hộp bao, trọng số 1.0 và 7.5.
Không có nhánh objectness: nhãn của nhánh phân lớp là metric căn chỉnh đã chuẩn hoá, một
số thực trong `[0, 1]` tỉ lệ với IoU mà ô đó đạt được, nên điểm phân lớp đã mang sẵn
thông tin về chất lượng định vị.

**Quy trình dữ liệu.** Ảnh và nhãn đọc theo pixel gốc. Mosaic ghép 4 ảnh lên canvas gấp
đôi rồi thu nhỏ, mỗi ảnh con dùng một hệ số thu phóng duy nhất nên tỉ lệ khung hình được
giữ nguyên; hộp bị cắt ở biên chỉ giữ lại khi còn hơn 30% diện tích. Augmentation gồm lật
ngang, Affine, độ sáng–tương phản, HSV, CLAHE, nhiễu Gauss hoặc làm mờ. Sau cùng ảnh được
letterbox về 640×640 với giá trị đệm 114 rồi chuẩn hoá theo mean/std của ImageNet.

Augmentation chạy ở độ phân giải gốc và không bao giờ tự resize. Việc resize và đệm do
đúng một hàm trong `utils/preprocess.py` đảm nhiệm, dùng chung cho cả huấn luyện lẫn suy
luận, nên phép biến đổi ngược hộp bao về ảnh gốc là nghịch đảo chính xác.

**Suy luận.** Đầu ra nhiều tầng được giải mã thành hộp và điểm, cắt về khung ảnh mạng,
lọc bằng ngưỡng độ tin cậy, rồi khử trùng lặp bằng NMS greedy tự cài chạy **độc lập cho
từng lớp** — hai vật khác lớp chồng lên nhau là hợp lệ và không được triệt tiêu nhau.
Cuối cùng hộp được đưa về toạ độ ảnh gốc. Khi bật TTA, hộp từ 10 lượt được gom cụm và lấy
trung bình có trọng số theo điểm bằng Weighted Box Fusion, kèm hệ số hạ điểm cho những
cụm chỉ được ít lượt tìm thấy.
