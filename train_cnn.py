# train_cnn.py
import torch, torchvision
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets, models
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
import json
import numpy as np

DATA_DIR = Path("data/crops_train")
MODEL_DIR = Path("models"); MODEL_DIR.mkdir(parents=True, exist_ok=True)
BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-3
IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def get_dataloaders():
    mean = [0.485, 0.456, 0.406]; std = [0.229, 0.224, 0.225]
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_ds = datasets.ImageFolder(DATA_DIR/"train", transform=train_tf)
    val_ds   = datasets.ImageFolder(DATA_DIR/"val", transform=eval_tf)
    test_ds  = datasets.ImageFolder(DATA_DIR/"test", transform=eval_tf)

    with open(MODEL_DIR/"idx_to_class.json", "w", encoding="utf-8") as f:
        json.dump({i:c for c,i in train_ds.class_to_idx.items()}, f, ensure_ascii=False, indent=2)

    return (
        DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True),
        DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True),
        DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True),
        len(train_ds.classes)
    )

def build_model(num_classes):
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    for p in m.parameters():
        p.requires_grad = True  # fine-tune toàn bộ; muốn nhanh thì freeze backbone
    in_f = m.fc.in_features
    m.fc = nn.Linear(in_f, num_classes)
    return m

def train_one_epoch(model, loader, criterion, optimizer):
    model.train(); total=0; correct=0; loss_sum=0.0
    for x,y in loader:
        x,y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward(); optimizer.step()
        loss_sum += loss.item()*x.size(0)
        pred = logits.argmax(1)
        correct += (pred==y).sum().item()
        total += y.size(0)
    return loss_sum/total, correct/total

@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval(); total=0; correct=0; loss_sum=0.0
    preds=[]; gts=[]
    for x,y in loader:
        x,y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = criterion(logits, y)
        loss_sum += loss.item()*x.size(0)
        pred = logits.argmax(1)
        correct += (pred==y).sum().item()
        total += y.size(0)
        preds.extend(pred.cpu().numpy()); gts.extend(y.cpu().numpy())
    return loss_sum/total, correct/total, np.array(preds), np.array(gts)

if __name__ == "__main__":
    train_loader, val_loader, test_loader, NUM_CLASSES = get_dataloaders()
    model = build_model(NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_acc, best_path = 0.0, MODEL_DIR/"best_model.pth"
    for epoch in range(1, EPOCHS+1):
        tl, ta = train_one_epoch(model, train_loader, criterion, optimizer)
        vl, va, _, _ = evaluate(model, val_loader, criterion)
        print(f"[{epoch:02d}] train_loss={tl:.4f} acc={ta:.3f} | val_loss={vl:.4f} acc={va:.3f}")
        if va > best_acc:
            best_acc = va
            torch.save(model.state_dict(), best_path)
            print(f"  ↳ saved: {best_path} (val_acc={best_acc:.3f})")

    # đánh giá test
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    tl, ta, preds, gts = evaluate(model, test_loader, criterion)
    print(f"TEST acc={ta:.3f}")
    print(classification_report(gts, preds, target_names=test_loader.dataset.classes, digits=3))
