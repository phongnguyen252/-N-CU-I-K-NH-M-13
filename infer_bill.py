# infer_bill.py
import json, cv2, torch
import torch.nn as nn
from torchvision import transforms, models
from pathlib import Path
from crop_tray import crop_and_save  # B1
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
MODEL_DIR = Path("models")

# tiền xử lý giống train
_mean = [0.485, 0.456, 0.406]; _std  = [0.229, 0.224, 0.225]
_eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(_mean, _std),
])

def load_class_map():
    with open(MODEL_DIR/"idx_to_class.json", "r", encoding="utf-8") as f:
        idx_to_class = json.load(f)
    class_to_idx = {v:int(k) for k,v in idx_to_class.items()}
    return idx_to_class, class_to_idx

def load_model(num_classes:int):
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    m.load_state_dict(torch.load(MODEL_DIR/"best_model.pth", map_location=DEVICE))
    m.eval().to(DEVICE)
    return m

def predict_one(model, img_path):
    img = Image.open(img_path).convert("RGB")
    x = _eval_tf(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(x)
        prob = torch.softmax(logits, dim=1)[0]
        cls_id = int(prob.argmax().item()); conf = float(prob.max().item())
    return cls_id, conf

def load_menu():
    with open("menu.json", "r", encoding="utf-8") as f:
        return json.load(f)

def normalize_label(label:str):
    # map tên model → khóa menu.json
    return label.replace(" ", "_").replace("-", "_")

def infer_tray(tray_img_path: str, min_items=4, conf_thr=0.40):
    idx_to_class, _ = load_class_map()
    model = load_model(num_classes=len(idx_to_class))
    menu = load_menu()

    crop_paths = crop_and_save(tray_img_path, Path("data/tmp_crops_infer"))
    if len(crop_paths) < min_items:
        raise ValueError(f"Yêu cầu ≥{min_items} món, ảnh chỉ có {len(crop_paths)} ô!")

    print(f"Đang nhận dạng {len(crop_paths)} ô món...")
    items = []
    for p in crop_paths:
        cls_id, conf = predict_one(model, p)
        label = idx_to_class[str(cls_id)]
        key = normalize_label(label)
        price = menu.get(key, 0)
        items.append((p.name, label, conf, price))

    # in hóa đơn
    total = 0
    print("\nKẾT QUẢ NHẬN DẠNG & TÍNH TIỀN")
    for i, (_, label, conf, price) in enumerate(items, 1):
        print(f"{i:02d}. {label:20s}  | conf={conf:.2f} | {price:,.0f} VND")
        total += price
    print("-" * 40)
    print(f"TỔNG CỘNG: {total:,.0f} VND")
    return items, total

if __name__ == "__main__":
    # ví dụ: python infer_bill.py data/trays_raw/khay_001.jpg
    import sys
    tray_path = sys.argv[1] if len(sys.argv) > 1 else "data/trays_raw/any_tray.jpg"
    infer_tray(tray_path)
