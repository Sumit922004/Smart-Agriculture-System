"""
Trains the disease classifier on real photos without hours of CPU time.

Method (standard transfer learning for small datasets): run every photo once
through EfficientNet-B0 pretrained on ImageNet to get a 1280-number feature
vector, then train only the final layer (multinomial logistic regression) on
those features. The trained layer is written into the app's existing
PlantDiseaseEfficientNet, so disease_prediction.py loads it unchanged.

Data (see ml_models/data_prep/):
  * lab:   datasets/disease_images            PlantVillage, all 12 classes
  * field: datasets/field/train, field/test   PlantDoc-corrected leaf crops, Plant Pathology 2021
                                              orchard photos, potato uncontrolled-environment photos

Data quality, before any training:
  * unreadable or tiny (<100 px) images are dropped
  * near-duplicates (perceptual hash) are dropped inside the training data, and any
    test / validation image matching a training image is removed, so copies can't
    inflate the scores

Honest evaluation:
  * settings are chosen on a field VALIDATION set split off the field training data
    (crops from one photo stay together)
  * the field TEST set is scored once, at the end, and never used to choose anything

Features are cached (datasets/_cache), so an interrupted run resumes where it stopped.
Run: python -m ml_models.train_disease_fast
"""
import os
import sys
import json
import time
import hashlib

import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from torchvision import models, transforms
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

ImageFile.LOAD_TRUNCATED_IMAGES = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml_models.disease_prediction import DISEASE_CLASSES, PlantDiseaseEfficientNet

HERE = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.join(HERE, 'datasets', 'disease_images')
FIELD_DIR = os.path.join(HERE, 'datasets', 'field')
CACHE = os.path.join(HERE, 'datasets', '_cache', 'disease_features.npz')
MODEL_OUT = os.path.join(HERE, 'saved_models', 'disease_model.pth')
META_OUT = os.path.join(HERE, 'saved_models', 'disease_model_meta.json')
SEED = 42
THREADS = 4          # keep the machine usable while features are extracted
MIN_SIDE = 100
DUP_BITS = 3         # perceptual-hash distance at or below which two images count as copies
FLIP = '|flip'

PREPROCESS = transforms.Compose([  # identical to disease_prediction.py inference
    transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])


def folder(cls):
    return cls.replace(' - ', '_').replace(' ', '_')


def list_images(root):
    out = []
    for idx, cls in enumerate(DISEASE_CLASSES):
        d = os.path.join(root, folder(cls))
        if os.path.isdir(d):
            out += [(os.path.join(d, f), idx) for f in sorted(os.listdir(d))
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp'))]
    return out


def source_group(path):
    """Leaf crops cut from one PlantDoc photo share a group, so they never straddle a split."""
    name = os.path.splitext(os.path.basename(path))[0]
    return name.rsplit('_', 1)[0] if name.startswith('pd_') else name


# ------------------------------------------------------------------ quality checks
def dhash(img, size=8):
    g = ImageOps.grayscale(img).resize((size + 1, size), Image.BILINEAR)
    px = np.asarray(g, dtype=np.int16)
    return int(''.join('1' if b else '0' for b in (px[:, 1:] > px[:, :-1]).flatten()), 2)


def quality_info(items, cache):
    """(path -> hash) for readable images of usable size; records rejects in cache."""
    info = {}
    for p, _ in items:
        key = 'q|' + p
        if key not in cache:
            try:
                with Image.open(p) as im:
                    ok = min(im.size) >= MIN_SIDE
                    cache[key] = dhash(im.convert('RGB')) if ok else -1
            except Exception:
                cache[key] = -2
        if cache[key] >= 0:
            info[p] = cache[key]
    return info


def dedupe(items, hashes, against=()):
    """Drop items whose image is a near-copy of an earlier kept item or of anything in `against`."""
    seen = np.zeros(len(items) + len(against), dtype=np.uint64)
    seen[:len(against)] = np.array(list(against), dtype=np.uint64)
    n_seen = len(against)
    kept, dropped = [], 0
    for p, y in items:
        h = hashes.get(p)
        if h is None:
            dropped += 1
            continue
        if n_seen:
            diff = np.bitwise_xor(seen[:n_seen], np.uint64(h))
            bits = np.unpackbits(diff.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
            if bits.min() <= DUP_BITS:
                dropped += 1
                continue
        kept.append((p, y))
        seen[n_seen] = h
        n_seen += 1
    return kept, dropped


# ------------------------------------------------------------------ features
def backbone():
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.eval()
    return m


@torch.no_grad()
def extract(keys, net, cache, deadline):
    todo = [k for k in keys if k not in cache]
    print(f'Features cached: {len(keys) - len(todo)}, to extract: {len(todo)}', flush=True)
    t0, batch, names = time.time(), [], []

    def flush():
        f = torch.flatten(net.avgpool(net.features(torch.stack(batch))), 1).numpy()
        for n, v in zip(names, f):
            cache[n] = v
        batch.clear()
        names.clear()

    for i, k in enumerate(todo, 1):
        path, flip = (k[:-len(FLIP)], True) if k.endswith(FLIP) else (k, False)
        img = Image.open(path).convert('RGB')
        batch.append(PREPROCESS(ImageOps.mirror(img) if flip else img))
        names.append(k)
        if len(batch) == 32:
            flush()
        if i % 640 == 0:
            print(f'  {i}/{len(todo)} ({time.time() - t0:.0f}s)', flush=True)
            save_cache(cache)
            if time.time() > deadline:
                print('Time budget reached; progress saved. Run again to continue.', flush=True)
                return False
    if batch:
        flush()
    save_cache(cache)
    return True


def load_cache():
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        if 'keys' in z:
            return dict(zip(z['keys'], z['vals']))
        return {k: v for k, v in zip(z['paths'], z['feats']) if v is not None}  # first-version cache
    return {}


def save_cache(cache):
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    keys = list(cache)
    vals = np.empty(len(keys), dtype=object)
    vals[:] = [cache[k] for k in keys]
    tmp = CACHE + '.tmp.npz'
    np.savez(tmp, keys=np.array(keys, dtype=object), vals=vals)
    os.replace(tmp, CACHE)


def matrix(items, cache, flips=False):
    keys = [(p, y) for p, y in items] + ([(p + FLIP, y) for p, y in items] if flips else [])
    return np.stack([cache[k] for k, _ in keys]).astype(np.float32), np.array([y for _, y in keys])


# ------------------------------------------------------------------ model
def fit(X, y, C, sample_weight=None):
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=4000, class_weight='balanced')
    clf.fit(scaler.transform(X), y, sample_weight=sample_weight)
    return scaler, clf


def accuracy(model, X, y):
    scaler, clf = model
    return float((clf.predict(scaler.transform(X)) == y).mean())


def per_class(model, X, y):
    scaler, clf = model
    pred = clf.predict(scaler.transform(X))
    return {DISEASE_CLASSES[c]: {'n': int((y == c).sum()), 'accuracy': round(float((pred[y == c] == c).mean()), 3)}
            for c in sorted(set(y))}


def counts(items):
    out = {}
    for _, y in items:
        out[DISEASE_CLASSES[y]] = out.get(DISEASE_CLASSES[y], 0) + 1
    return out


def main(budget_s=520):
    deadline = time.time() + budget_s
    torch.set_num_threads(THREADS)
    cache = load_cache()

    lab = list_images(LAB_DIR)
    field_train = list_images(os.path.join(FIELD_DIR, 'train'))
    field_test = list_images(os.path.join(FIELD_DIR, 'test'))

    # ---- quality checks
    hashes = quality_info(lab + field_train + field_test, cache)
    rejected = len(lab) + len(field_train) + len(field_test) - len(hashes)
    lab, d_lab = dedupe(lab, hashes)
    field_train, d_ft = dedupe(field_train, hashes, against=[hashes[p] for p, _ in lab])
    train_hashes = [hashes[p] for p, _ in lab + field_train]
    field_test, d_leak = dedupe(field_test, hashes, against=train_hashes)
    print(f'Quality: {rejected} unreadable/tiny images dropped; duplicates dropped: {d_lab} lab, {d_ft} field-train; '
          f'{d_leak} field-test images removed because they matched training images')
    print(f'Clean data -> lab: {len(lab)}, field train: {len(field_train)}, field test: {len(field_test)}')

    keys = [p for p, _ in lab + field_train + field_test] + [p + FLIP for p, _ in field_train]
    if not extract(keys, backbone(), cache, deadline):
        sys.exit(3)

    # ---- splits (all leak-checked)
    lab_tr, lab_val = train_test_split(lab, test_size=0.2, random_state=SEED, stratify=[y for _, y in lab])
    lab_tr_hash = [hashes[p] for p, _ in lab_tr]
    lab_val, d_lv = dedupe(lab_val, hashes, against=lab_tr_hash)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    tr_idx, va_idx = next(gss.split(field_train, groups=[source_group(p) for p, _ in field_train]))
    f_tr = [field_train[i] for i in tr_idx]
    f_val, d_fv = dedupe([field_train[i] for i in va_idx], hashes, against=lab_tr_hash + [hashes[p] for p, _ in f_tr])
    print(f'Splits: lab train {len(lab_tr)} / lab val {len(lab_val)}; field train {len(f_tr)} / field val {len(f_val)} '
          f'(removed {d_lv + d_fv} validation near-copies)')

    X_lt, y_lt = matrix(lab_tr, cache)
    X_lv, y_lv = matrix(lab_val, cache)
    X_ft, y_ft = matrix(f_tr, cache, flips=True)
    X_fv, y_fv = matrix(f_val, cache)
    X_te, y_te = matrix(field_test, cache)

    print('\nChoosing settings on the field VALIDATION set:')
    print(f'{"field weight":>12s} {"C":>5s} {"lab val":>8s} {"field val":>10s}')
    best = None
    for fw in (1.0, 3.0):
        X = np.vstack([X_lt, X_ft])
        y = np.concatenate([y_lt, y_ft])
        w = np.concatenate([np.ones(len(y_lt)), np.full(len(y_ft), fw)])
        for C in (0.05, 0.2, 1.0):
            m = fit(X, y, C, w)
            lv, fv = accuracy(m, X_lv, y_lv), accuracy(m, X_fv, y_fv)
            print(f'{fw:12.1f} {C:5.2f} {lv * 100:7.1f}% {fv * 100:9.1f}%', flush=True)
            if best is None or fv > best['field_val']:
                best = {'fw': fw, 'C': C, 'lab_val': lv, 'field_val': fv, 'model': m}

    test_acc = accuracy(best['model'], X_te, y_te)
    field_detail = per_class(best['model'], X_te, y_te)
    print(f"\nChosen: field weight {best['fw']}, C={best['C']}")
    print(f"FINAL TEST (never used for any choice): lab {best['lab_val'] * 100:.1f}%, field {test_acc * 100:.1f}% on {len(y_te)} field photos")
    for k, v in field_detail.items():
        print(f'  field  {k:26s} {v["accuracy"] * 100:5.1f}%  ({v["n"]} photos)')

    # ---- final layer on all clean training data (field test never used)
    X_all = np.vstack([matrix(lab, cache)[0], matrix(field_train, cache, flips=True)[0]])
    y_all = np.concatenate([matrix(lab, cache)[1], matrix(field_train, cache, flips=True)[1]])
    w_all = np.concatenate([np.ones(len(lab)), np.full(2 * len(field_train), best['fw'])])
    scaler, clf = fit(X_all, y_all, best['C'], w_all)

    # Fold the standardisation into one linear layer: W' = W / sd, b' = b - W' . mean
    W = clf.coef_ / scaler.scale_
    b = clf.intercept_ - W @ scaler.mean_
    model = PlantDiseaseEfficientNet(num_classes=len(DISEASE_CLASSES))
    model.base_model.load_state_dict({k: v for k, v in backbone().state_dict().items()
                                      if not k.startswith('classifier.1')}, strict=False)
    with torch.no_grad():
        model.base_model.classifier[1].weight.copy_(torch.tensor(W, dtype=torch.float32))
        model.base_model.classifier[1].bias.copy_(torch.tensor(b, dtype=torch.float32))
    model.eval()

    sample = field_test[:40] + lab_val[:40]
    with torch.no_grad():
        imgs = torch.stack([PREPROCESS(Image.open(p).convert('RGB')) for p, _ in sample])
        net_pred = model(imgs).argmax(1).numpy()
    lr_pred = clf.predict(scaler.transform(np.stack([cache[p] for p, _ in sample])))
    agree = float((net_pred == lr_pred).mean())
    print(f'\nFolded network matches classifier on {agree * 100:.0f}% of a {len(sample)}-photo check')
    if agree < 0.97:
        raise SystemExit('Folded model disagrees with the classifier; not saving.')

    # Score the exact layer being saved (refit on all training data) on the untouched field
    # test set, with and without the farmer naming the crop (the app lets them).
    logits = X_te @ W.T + b
    crop_of = [c.split(' - ')[0] for c in DISEASE_CLASSES]
    masked = logits.copy()
    for i, t in enumerate(y_te):
        masked[i, [j for j in range(len(DISEASE_CLASSES)) if crop_of[j] != crop_of[t]]] = -np.inf
    saved_any, saved_crop = float((logits.argmax(1) == y_te).mean()), float((masked.argmax(1) == y_te).mean())
    field_detail = {DISEASE_CLASSES[c]: {'n': int((y_te == c).sum()),
                                         'accuracy': round(float((logits.argmax(1)[y_te == c] == c).mean()), 3),
                                         'accuracy_crop_given': round(float((masked.argmax(1)[y_te == c] == c).mean()), 3)}
                    for c in sorted(set(y_te))}
    print(f'Saved model on the field test: {saved_any * 100:.1f}% (crop unknown), {saved_crop * 100:.1f}% (crop given)')

    torch.save(model.state_dict(), MODEL_OUT)
    meta = {'status': 'complete', 'method': 'ImageNet EfficientNet-B0 features + trained final layer',
            'trained_on': 'PlantVillage lab photos + PlantDoc, Plant Pathology 2021 and potato field photos',
            'images': int(len(lab) + len(field_train)), 'lab_images': len(lab), 'field_images': len(field_train),
            'lab_accuracy': round(best['lab_val'], 4), 'field_accuracy': round(saved_any, 4),
            'field_accuracy_crop_given': round(saved_crop, 4),
            'val_accuracy': round(best['lab_val'], 4), 'epoch': 1,
            'field_test_photos': int(len(y_te)), 'field_classes_tested': len(field_detail),
            'field_per_class': field_detail,
            'quality': {'rejected_unreadable_or_tiny': rejected, 'duplicates_dropped': d_lab + d_ft,
                        'test_leaks_removed': d_leak},
            'class_counts': {'lab': counts(lab), 'field_train': counts(field_train), 'field_test': counts(field_test)},
            'updated': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(META_OUT, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print(f'Saved {MODEL_OUT} and disease_model_meta.json')


if __name__ == '__main__':
    main()
