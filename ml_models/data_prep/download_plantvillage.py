"""
PlantVillage lab photos (github.com/spMohanty/PlantVillage-Dataset, colour images)
for the app's 12 disease classes, up to MAX_PER_CLASS each. Resumable.

Run: python -m ml_models.data_prep.download_plantvillage
"""
import os
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'datasets', 'disease_images')
API = 'https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/raw/color/'
UA = {'User-Agent': 'AgriSmartAI/1.0'}
MAX_PER_CLASS = 1000  # the GitHub listing API returns at most 1000 files per folder

REPO_CLASS_MAP = {
    'Apple_Black_Rot': 'Apple___Black_rot',
    'Apple_Cedar_Apple_Rust': 'Apple___Cedar_apple_rust',
    'Apple_Healthy': 'Apple___healthy',
    'Corn_Common_Rust': 'Corn_(maize)___Common_rust_',
    'Corn_Gray_Leaf_Spot': 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_Healthy': 'Corn_(maize)___healthy',
    'Potato_Early_Blight': 'Potato___Early_blight',
    'Potato_Late_Blight': 'Potato___Late_blight',
    'Potato_Healthy': 'Potato___healthy',
    'Tomato_Bacterial_Spot': 'Tomato___Bacterial_spot',
    'Tomato_Early_Blight': 'Tomato___Early_blight',
    'Tomato_Healthy': 'Tomato___healthy',
}


def fetch(item, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return True
    try:
        req = urllib.request.Request(item['download_url'], headers=UA)
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        with open(dest, 'wb') as f:
            f.write(data)
        return True
    except Exception as e:
        print(f'    failed {item["name"]}: {e}', flush=True)
        return False


def main():
    for folder, repo in REPO_CLASS_MAP.items():
        out_dir = os.path.join(OUT, folder)
        os.makedirs(out_dir, exist_ok=True)
        req = urllib.request.Request(API + urllib.parse.quote(repo), headers=UA)
        with urllib.request.urlopen(req, timeout=30) as r:
            items = [i for i in json.loads(r.read()) if i['name'].lower().endswith('.jpg')]
        items = items[:MAX_PER_CLASS]
        # Same naming as the first download (index in listing order), so existing files are reused.
        jobs = [(it, os.path.join(out_dir, f'{n:04d}.jpg')) for n, it in enumerate(items)]
        with ThreadPoolExecutor(max_workers=12) as ex:
            ok = sum(ex.map(lambda j: fetch(*j), jobs))
        print(f'{folder:24s} {ok}/{len(items)} images', flush=True)


if __name__ == '__main__':
    main()
