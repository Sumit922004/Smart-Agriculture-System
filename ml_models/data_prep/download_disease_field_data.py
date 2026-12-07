"""
Downloads real FIELD photos for the disease model into datasets/field/{train,test}/<Class>/.
Resumable: files already on disk are skipped, so rerun until every source reports done.

Sources (all openly licensed, all real-world photos, not lab shots):
  plantdoc  KeenForgeAI/PlantDoc-corrected (CC BY 4.0). Web photos with hand-drawn leaf
            boxes; each box is cropped to a single-leaf image. Leakage-free official split.
  orchard   timm/plant-pathology-2021 (Apache-2.0), Cornell apple-orchard photos.
            Single-label images only. "frog_eye_leaf_spot" is the leaf stage of apple
            black rot (Botryosphaeria obtusa). Train split -> train, validation -> test.
  potato    Project-AgML/potato_leaf_disease_classification (CC BY 4.0), "Potato leaf
            disease dataset in uncontrolled environment". Healthy and Phytophthora
            (late blight) only; split 80/20 by a fixed hash.

Run: python -m ml_models.data_prep.download_disease_field_data [plantdoc|orchard|potato] [--max-seconds N]
"""
import io
import os
import sys
import csv
import time
import hashlib
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image, ImageOps

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'datasets', 'field')
UA = {'User-Agent': 'AgriSmartAI/1.0 (research)'}
MAX_SIDE = 640
ROWS_API = 'https://datasets-server.huggingface.co/rows'

PLANTDOC_MAP = {
    'Apple Rust Leaf': 'Apple_Cedar_Apple_Rust', 'Apple Leaf': 'Apple_Healthy',
    'Corn Rust Leaf': 'Corn_Common_Rust', 'Corn Gray Leaf Spot': 'Corn_Gray_Leaf_Spot',
    'Potato Leaf Early Blight': 'Potato_Early_Blight', 'Potato Leaf Late Blight': 'Potato_Late_Blight',
    'Potato Leaf': 'Potato_Healthy', 'Tomato Leaf Bacterial Spot': 'Tomato_Bacterial_Spot',
    'Tomato Early Blight Leaf': 'Tomato_Early_Blight', 'Tomato Leaf': 'Tomato_Healthy',
}
ORCHARD_MAP = {'healthy': 'Apple_Healthy', 'rust': 'Apple_Cedar_Apple_Rust', 'frog_eye_leaf_spot': 'Apple_Black_Rot'}
ORCHARD_PER_CLASS = {'train': 250, 'validation': 80}
POTATO_MAP = {2: 'Potato_Healthy', 5: 'Potato_Late_Blight'}


def save(img, split, cls, name):
    d = os.path.join(OUT, split, cls)
    os.makedirs(d, exist_ok=True)
    img = ImageOps.exif_transpose(img).convert('RGB')
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    img.save(os.path.join(d, name), 'JPEG', quality=90)


def exists(split, cls, name):
    return os.path.exists(os.path.join(OUT, split, cls, name))


def get(url, **kw):
    for attempt in range(4):
        try:
            r = requests.get(url, headers=UA, timeout=60, **kw)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503):
                time.sleep(5 * (attempt + 1))
                continue
            return None
        except requests.exceptions.RequestException:
            time.sleep(3 * (attempt + 1))
    return None


# ------------------------------------------------------------------ PlantDoc
def plantdoc(deadline):
    base = 'https://huggingface.co/datasets/KeenForgeAI/PlantDoc-corrected/resolve/main'
    for src_split, dst_split in (('train', 'train'), ('val', 'train'), ('test', 'test')):
        rows = list(csv.DictReader(io.StringIO(get(f'{base}/csv/{src_split}_labels.csv').text)))
        by_file = {}
        for r in rows:
            if r['class'] in PLANTDOC_MAP:
                w, h = int(r['xmax']) - int(r['xmin']), int(r['ymax']) - int(r['ymin'])
                if w >= 64 and h >= 64:
                    by_file.setdefault(r['filename'], []).append(r)

        def work(item):
            if time.time() > deadline:
                return 0
            fname, boxes = item
            names = [f'pd_{src_split}_{os.path.splitext(fname)[0]}_{i}.jpg' for i in range(len(boxes))]
            if all(exists(dst_split, PLANTDOC_MAP[b['class']], n) for b, n in zip(boxes, names)):
                return len(boxes)
            r = get(f'{base}/images/{src_split}/{urllib.parse.quote(fname)}')
            if r is None:
                return 0
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(r.content))).convert('RGB')
            done = 0
            for b, n in zip(boxes, names):
                x0, y0, x1, y1 = (int(b[k]) for k in ('xmin', 'ymin', 'xmax', 'ymax'))
                pad_x, pad_y = int((x1 - x0) * 0.08), int((y1 - y0) * 0.08)
                crop = img.crop((max(0, x0 - pad_x), max(0, y0 - pad_y),
                                 min(img.width, x1 + pad_x), min(img.height, y1 + pad_y)))
                save(crop, dst_split, PLANTDOC_MAP[b['class']], n)
                done += 1
            return done

        with ThreadPoolExecutor(max_workers=10) as ex:
            n = sum(ex.map(work, by_file.items()))
        total = sum(len(v) for v in by_file.values())
        print(f'plantdoc {src_split:5s}: {n}/{total} leaf crops saved', flush=True)
        if time.time() > deadline:
            return False
    return True


# ------------------------------------------------------------------ orchard (Plant Pathology 2021)
def orchard(deadline):
    ds = 'timm/plant-pathology-2021'
    complete = True
    for split, dst in (('train', 'train'), ('validation', 'test')):
        quota = ORCHARD_PER_CLASS[split]
        have = {c: sum(1 for f in os.listdir(os.path.join(OUT, dst, c)) if f.startswith('pp_'))
                if os.path.isdir(os.path.join(OUT, dst, c)) else 0 for c in ORCHARD_MAP.values()}
        offset = 0
        while min(have.values()) < quota and time.time() < deadline:
            r = get(ROWS_API, params={'dataset': ds, 'config': 'default', 'split': split,
                                      'offset': offset, 'length': 100})
            if r is None:
                print(f'orchard {split}: rows API unavailable at offset {offset}', flush=True)
                break
            rows = r.json().get('rows', [])
            if not rows:
                break
            jobs = []
            for row in rows:
                lab = row['row']['label_names']
                if len(lab) != 1 or lab[0] not in ORCHARD_MAP:
                    continue
                cls = ORCHARD_MAP[lab[0]]
                name = f"pp_{row['row']['image_id']}.jpg"
                if exists(dst, cls, name):
                    continue
                if have[cls] < quota:
                    have[cls] += 1
                    jobs.append((row['row']['image']['src'], cls, name))

            def work(job):
                src, cls, name = job
                resp = get(src)
                if resp is None:
                    return False
                save(Image.open(io.BytesIO(resp.content)), dst, cls, name)
                return True

            with ThreadPoolExecutor(max_workers=10) as ex:
                list(ex.map(work, jobs))
            offset += 100
        print(f'orchard {split:10s} -> {dst}: ' + ', '.join(f'{c} {n}/{quota}' for c, n in have.items()), flush=True)
        complete = complete and min(have.values()) >= quota
    return complete


# ------------------------------------------------------------------ potato (uncontrolled environment)
def potato(deadline):
    ds = 'Project-AgML/potato_leaf_disease_classification'
    offset, saved = 0, 0
    while time.time() < deadline:
        r = get(ROWS_API, params={'dataset': ds, 'config': 'default', 'split': 'train', 'offset': offset, 'length': 100})
        if r is None:
            print(f'potato: rows API unavailable at offset {offset}', flush=True)
            return False
        rows = r.json().get('rows', [])
        if not rows:
            print(f'potato: done, {saved} new images', flush=True)
            return True
        jobs = []
        for row in rows:
            label = row['row']['label']
            if label not in POTATO_MAP:
                continue
            key = f"{offset}_{row['row_idx']}"
            split = 'test' if int(hashlib.md5(key.encode()).hexdigest(), 16) % 5 == 0 else 'train'
            name = f'pt_{row["row_idx"]}.jpg'
            if not exists(split, POTATO_MAP[label], name):
                jobs.append((row['row']['image']['src'], split, POTATO_MAP[label], name))

        def work(job):
            src, split, cls, name = job
            resp = get(src)
            if resp is None:
                return False
            save(Image.open(io.BytesIO(resp.content)), split, cls, name)
            return True

        with ThreadPoolExecutor(max_workers=10) as ex:
            saved += sum(ex.map(work, jobs))
        offset += 100
    print(f'potato: stopped at offset {offset} (time budget), {saved} new images', flush=True)
    return False


if __name__ == '__main__':
    budget = int(sys.argv[sys.argv.index('--max-seconds') + 1]) if '--max-seconds' in sys.argv else 520
    deadline = time.time() + budget
    wanted = [a for a in sys.argv[1:] if a in ('plantdoc', 'orchard', 'potato')] or ['plantdoc', 'potato', 'orchard']
    status = {}
    for name in wanted:
        if time.time() > deadline:
            status[name] = 'not started (time budget)'
            continue
        status[name] = 'complete' if {'plantdoc': plantdoc, 'orchard': orchard, 'potato': potato}[name](deadline) else 'incomplete - rerun'
    print('\nSTATUS:', status)
