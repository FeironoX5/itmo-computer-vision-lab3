import csv
import io
import json
import re
import time
from pathlib import Path

import requests
from PIL import Image

from common import DATA_ROOT

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "ITMO-ComputerVision-Lab3/1.0 (educational project; python-requests)"
HEADERS = {"User-Agent": USER_AGENT}
OUTPUT = DATA_ROOT / "collected_test"

CLASSES = [
    ("rose", "роза", "Rosa flower"),
    ("lotus", "лотос", "Nelumbo nucifera flower"),
    ("hibiscus", "гибискус", "Hibiscus rosa-sinensis flower"),
    ("passion-flower", "страстоцвет", "Passiflora flower"),
    ("foxglove", "наперстянка", "Digitalis purpurea flower"),
    ("common-dandelion", "одуванчик", "Taraxacum officinale flower"),
    ("azalea", "азалия", "Rhododendron azalea flower"),
    ("petunia", "петуния", "Petunia flower"),
]

ALLOWED_LICENSES = ("cc0", "cc by", "cc-by", "public domain", "pd-")
TAG = re.compile(r"<[^>]+>")


def clean(value):
    if not value:
        return ""
    return re.sub(r"\s+", " ", TAG.sub("", value)).strip()


def search_images(query, limit=50):
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrnamespace": 6,
        "gsrlimit": limit,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|size|sha1",
        "iiurlwidth": 1280,
    }
    response = requests.get(API, params=params, headers=HEADERS, timeout=40)
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", {})
    return sorted(pages.values(), key=lambda page: page.get("index", 0))


def download(page, destination):
    info = page["imageinfo"][0]
    metadata = info.get("extmetadata", {})
    license_name = clean(metadata.get("LicenseShortName", {}).get("value", ""))
    if not any(token in license_name.lower() for token in ALLOWED_LICENSES):
        return None
    width = info.get("width", 0)
    height = info.get("height", 0)
    if min(width, height) < 500:
        return None
    url = info.get("thumburl") or info.get("url")
    response = requests.get(url, headers=HEADERS, timeout=60)
    response.raise_for_status()
    image = Image.open(io.BytesIO(response.content))
    image.load()
    if image.mode != "RGB":
        image = image.convert("RGB")
    if max(image.size) < 600:
        return None
    image.thumbnail((1280, 1280))
    image.save(destination, "JPEG", quality=92)
    author = clean(metadata.get("Artist", {}).get("value", "")) or "unknown"
    return {
        "filename": str(destination.relative_to(OUTPUT)),
        "label": destination.parent.name,
        "commons_title": page.get("title", ""),
        "source_url": info.get("descriptionurl", ""),
        "license": license_name,
        "author": author,
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for slug, label, query in CLASSES:
        folder = OUTPUT / slug
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.jpg"):
            old.unlink()
        saved = 0
        seen = set()
        pages = search_images(query)
        print(f"{slug}: {len(pages)} candidates", flush=True)
        for page in pages:
            if saved >= 8:
                break
            info = page.get("imageinfo", [{}])[0]
            digest = info.get("sha1")
            if not digest or digest in seen:
                continue
            seen.add(digest)
            destination = folder / f"{saved + 1:02d}.jpg"
            try:
                record = download(page, destination)
            except Exception as error:
                print(f"  skip {page.get('title')}: {error}", flush=True)
                continue
            if record is None:
                continue
            record["label"] = label
            manifest.append(record)
            saved += 1
            print(f"  saved {saved}/8 {page.get('title')}", flush=True)
            time.sleep(0.2)
        if saved < 8:
            print(f"  WARNING: only {saved} images for {slug}", flush=True)

    with open(OUTPUT / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["filename", "label", "commons_title", "source_url", "license", "author"],
        )
        writer.writeheader()
        writer.writerows(manifest)
    print(f"total {len(manifest)} images", flush=True)
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
