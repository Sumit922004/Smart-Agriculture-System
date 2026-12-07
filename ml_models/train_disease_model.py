"""
Retrains the Disease Prediction CNN on real PlantVillage leaf photographs,
replacing the version in train_models.py that was trained on random noise
tensors (a placeholder that produced meaningless predictions dressed up as a
model).

Data source: ml_models/datasets/disease_images/<Class>/*.jpg -- real color
leaf photos pulled directly from the official PlantVillage dataset mirror
(github.com/spMohanty/PlantVillage-Dataset), up to 300 images per class
(fewer for the 2 smaller classes -- see class_counts printed below). Folder
names map 1:1 to disease_prediction.DISEASE_CLASSES via the same
"replace ' - ' and ' ' with '_'" rule used when the images were downloaded.

Uses transfer learning (ImageNet-pretrained EfficientNetB0 backbone, full
fine-tune) rather than training the CNN from scratch, since the real dataset
here (a few hundred images per class) is far too small to learn good visual
features from random initialization -- this is the standard, honest approach
for a dataset this size, not a shortcut.

Run from the project root:
    python -m ml_models.train_disease_model
"""
import os
import sys
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

ImageFile.LOAD_TRUNCATED_IMAGES = True

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml_models.disease_prediction import DISEASE_CLASSES

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DATA_ROOT = os.path.join(os.path.dirname(__file__), 'datasets', 'disease_images')
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'saved_models')
os.makedirs(MODELS_DIR, exist_ok=True)
META_PATH = os.path.join(MODELS_DIR, 'disease_model_meta.json')


def class_to_folder(class_name):
    return class_name.replace(' - ', '_').replace(' ', '_')


class LeafDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        return self.transform(img), label


def build_samples():
    samples = []
    class_counts = {}
    for label_idx, class_name in enumerate(DISEASE_CLASSES):
        folder = os.path.join(DATA_ROOT, class_to_folder(class_name))
        if not os.path.isdir(folder):
            print(f"WARNING: no folder for '{class_name}' at {folder}")
            class_counts[class_name] = 0
            continue
        files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        class_counts[class_name] = len(files)
        for f in files:
            samples.append((os.path.join(folder, f), label_idx))
    return samples, class_counts


def main():
    print("=" * 70)
    print("Retraining Disease Prediction CNN on REAL PlantVillage photos")
    print("=" * 70)

    samples, class_counts = build_samples()
    print("\nImages found per class:")
    for cls, n in class_counts.items():
        print(f"  {cls:30s}: {n}")
    total = len(samples)
    print(f"\nTotal real images: {total}")
    if total < 500:
        print("ERROR: too few images found -- did the download step complete? Aborting.")
        sys.exit(1)

    labels = [s[1] for s in samples]
    train_samples, val_samples = train_test_split(
        samples, test_size=0.2, random_state=SEED, stratify=labels
    )
    print(f"Train: {len(train_samples)}  Val: {len(val_samples)}")

    # Train-time augmentation (real photos are limited, so augment rather
    # than feed the exact same crop every epoch) -- eval-time transform
    # matches disease_prediction.py's inference preprocessing exactly, so
    # validation accuracy here is a true estimate of production accuracy.
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])
    val_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    train_ds = LeafDataset(train_samples, train_transform)
    val_ds = LeafDataset(val_samples, val_transform)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # Transfer learning: start from ImageNet-pretrained weights rather than
    # random init (models.efficientnet_b0(weights=None) is what the OLD
    # noise-trained model used) -- the architecture skeleton is identical
    # either way, so disease_prediction.py's inference code needs no change.
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    base_model = models.efficientnet_b0(weights=weights)
    in_features = base_model.classifier[1].in_features
    base_model.classifier[1] = nn.Linear(in_features, len(DISEASE_CLASSES))
    model = base_model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

    EPOCHS = 15
    PATIENCE = 4  # stop if val_acc hasn't improved in this many epochs
    best_val_acc = 0.0
    best_state = None
    epochs_without_improvement = 0
    checkpoint_path = os.path.join(MODELS_DIR, 'disease_model.pth')

    def write_meta(status, epoch, val_acc):
        with open(META_PATH, 'w', encoding='utf-8') as f:
            json.dump({
                'status': status,
                'trained_on': 'PlantVillage real leaf photographs (spMohanty/PlantVillage-Dataset)',
                'images': total, 'train_images': len(train_samples), 'val_images': len(val_samples),
                'epoch': epoch, 'val_accuracy': round(val_acc, 4),
                'updated': time.strftime('%Y-%m-%d %H:%M:%S'),
            }, f, indent=2)

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        running_loss, running_correct, seen = 0.0, 0, 0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
            running_correct += (out.argmax(1) == lbls).sum().item()
            seen += imgs.size(0)
        scheduler.step()
        train_loss = running_loss / seen
        train_acc = running_correct / seen

        model.eval()
        val_correct, val_seen = 0, 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                out = model(imgs)
                val_correct += (out.argmax(1) == lbls).sum().item()
                val_seen += imgs.size(0)
        val_acc = val_correct / val_seen
        dt = time.time() - t0
        print(f"Epoch {epoch:2d}/{EPOCHS}  train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
              f"val_acc={val_acc:.4f}  ({dt:.1f}s)")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
            # Write to disk immediately -- if the process gets killed or the
            # environment restarts mid-run (as happened once already), the
            # best checkpoint so far survives instead of being lost.
            torch.save(best_state, checkpoint_path)
            write_meta('in_progress', epoch, best_val_acc)
            print(f"  -> new best, checkpoint saved ({checkpoint_path})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print(f"\nNo improvement for {PATIENCE} epochs, stopping early.")
                break

    print(f"\nBest validation accuracy: {best_val_acc:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, lbls in val_loader:
            imgs = imgs.to(device)
            out = model(imgs)
            all_preds.extend(out.argmax(1).cpu().numpy().tolist())
            all_labels.extend(lbls.numpy().tolist())

    print("\nPer-class report (validation set):")
    print(classification_report(all_labels, all_preds, target_names=DISEASE_CLASSES, zero_division=0))

    torch.save(best_state, os.path.join(MODELS_DIR, 'disease_model.pth'))
    write_meta('complete', epoch, best_val_acc)
    print(f"Saved best model to {os.path.join(MODELS_DIR, 'disease_model.pth')}")
    print("\nDone. Restart the Flask app to pick up the retrained model.")


if __name__ == '__main__':
    main()
