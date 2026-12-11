import csv
import json
import time

import requests
from PIL import Image
import io

from common import DATA_ROOT

API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "ITMO-ComputerVision-Lab3/1.0 (educational project; python-requests)"}
OUTPUT = DATA_ROOT / "collected_test"
QUERIES = {
    "rose": "Rosa flower",
    "lotus": "Nelumbo nucifera flower",
    "hibiscus": "Hibiscus rosa-sinensis flower",
    "passion-flower": "Passiflora flower",
    "foxglove": "Digitalis purpurea flower",
    "common-dandelion": "Taraxacum officinale yellow flower",
    "azalea": "Rhododendron azalea flower",
    "petunia": "Petunia flower",
}
LABELS = {
    "rose": "роза",
    "lotus": "лотос",
    "hibiscus": "гибискус",
    "passion-flower": "страстоцвет",
    "foxglove": "наперстянка",
    "common-dandelion": "одуванчик",
    "azalea": "азалия",
    "petunia": "петуния",
}
REPLACE = [
    ("common-dandelion", "01.jpg"),
    ("common-dandelion", "05.jpg"),
]
BAD_WORDS = ("stereo", "collage", "montage", "side view", "pair", "knop", "seed", "clock", "zaad", "vrucht", "pluis", "bud")
ALLOWED = ("cc0", "cc by", "cc-by", "public domain", "pd-")


def clean(value):
    import re

    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", value or "")).strip()


def search(query):
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrnamespace": 6,
        "gsrlimit": 50,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|size|sha1",
        "iiurlwidth": 1280,
    }
    response = requests.get(API, params=params, headers=HEADERS, timeout=40)
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", {})
    return sorted(pages.values(), key=lambda page: page.get("index", 0))


def main():
    manifest = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    by_name = {record["filename"]: record for record in manifest}
    used_titles = {record["commons_title"] for record in manifest}
    for slug, name in REPLACE:
        key = f"{slug}/{name}"
        destination = OUTPUT / slug / name
        pages = search(QUERIES[slug])
        replaced = False
        for page in pages:
            title = page.get("title", "")
            if title in used_titles or any(word in title.lower() for word in BAD_WORDS):
                continue
            info = page.get("imageinfo", [{}])[0]
            metadata = info.get("extmetadata", {})
            license_name = clean(metadata.get("LicenseShortName", {}).get("value", ""))
            if not any(token in license_name.lower() for token in ALLOWED):
                continue
            url = info.get("thumburl") or info.get("url")
            width, height = info.get("width", 0), info.get("height", 0)
            if min(width, height) < 500 or max(width, height) / max(min(width, height), 1) > 2.2:
                continue
            try:
                response = requests.get(url, headers=HEADERS, timeout=60)
                response.raise_for_status()
                image = Image.open(io.BytesIO(response.content))
                image.load()
            except Exception as error:
                print("skip", title, error)
                continue
            if image.mode != "RGB":
                image = image.convert("RGB")
            if max(image.size) < 600:
                continue
            image.thumbnail((1280, 1280))
            image.save(destination, "JPEG", quality=92)
            by_name[key].update(
                {
                    "commons_title": title,
                    "source_url": info.get("descriptionurl", ""),
                    "license": license_name,
                    "author": clean(metadata.get("Artist", {}).get("value", "")) or "unknown",
                }
            )
            used_titles.add(title)
            replaced = True
            print("replaced", key, "->", title, flush=True)
            time.sleep(0.2)
            break
        if not replaced:
            print("NOT replaced", key, flush=True)

    rows = [by_name[record["filename"]] for record in manifest]
    with open(OUTPUT / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["filename", "label", "commons_title", "source_url", "license", "author"],
        )
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / "manifest.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("done", len(rows))


if __name__ == "__main__":
    main()
