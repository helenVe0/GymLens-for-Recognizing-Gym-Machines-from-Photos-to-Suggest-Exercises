"""Scrape training images from Bing using the queries in classes.json.

Images go to <out>/<class>/ and every download is recorded in <out>/manifest.csv
(path, class, query, source URL, source domain, related_image_group).
prepare_data.py keeps images of the same related_image_group (= source domain)
on the same side of the train/val split.

Examples:
    # web images (product shots, people training, ...)
    python crawler.py --queries search_queries --out data/raw

    # phone photos of empty machines (used-equipment listings, gym floors)
    python crawler.py --queries phone_queries --out data/raw_phone

    # only some classes
    python crawler.py --queries phone_queries --out data/raw_phone --classes grip_forearm vertical_climber

Afterwards run dedup.py and check the images by hand.
"""
import argparse
import csv
import json
import os
import threading
from urllib.parse import urlparse

from icrawler import ImageDownloader
from icrawler.builtin import BingImageCrawler

FIELDS = ["path", "class_label", "query", "source_url", "source_domain", "related_image_group"]


class RecordingDownloader(ImageDownloader):
    """ImageDownloader that remembers which URL each saved file came from."""
    records, lock = [], threading.Lock()
    label = query = None

    def process_meta(self, task):
        if task.get("success"):
            url = task["file_url"]
            domain = urlparse(url).netloc.removeprefix("www.")
            with self.lock:
                self.records.append({
                    "path": f"{self.label}/{task['filename']}", "class_label": self.label,
                    "query": self.query, "source_url": url,
                    "source_domain": domain, "related_image_group": domain,
                })


def read_manifest(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", default="search_queries",
                    help="which query list in classes.json to use (search_queries or phone_queries)")
    ap.add_argument("--out", default="data/raw", help="output folder")
    ap.add_argument("--classes", nargs="*", help="only these classes (default: all)")
    ap.add_argument("--max-num", type=int, default=50, help="max images per query")
    ap.add_argument("--min-size", type=int, default=200, help="min width/height in px")
    ap.add_argument("--threads", type=int, default=4, help="download threads (keep <= 6)")
    args = ap.parse_args()

    with open("classes.json") as f:
        classes = json.load(f)
    unknown = set(args.classes or []) - set(classes)
    if unknown:
        ap.error(f"unknown classes: {sorted(unknown)}")

    manifest_path = os.path.join(args.out, "manifest.csv")
    for label in args.classes or classes:
        out_dir = os.path.join(args.out, label)
        os.makedirs(out_dir, exist_ok=True)  # "auto" offset needs the folder to exist
        for q in classes[label].get(args.queries, []):
            RecordingDownloader.label, RecordingDownloader.query = label, q
            crawler = BingImageCrawler(downloader_cls=RecordingDownloader,
                                       storage={"root_dir": out_dir}, downloader_threads=args.threads)
            crawler.crawl(keyword=q, max_num=args.max_num,
                          min_size=(args.min_size, args.min_size), file_idx_offset="auto")

    # merge with an existing manifest; a re-downloaded file name replaces its old row
    rows = {r["path"]: r for r in read_manifest(manifest_path)}
    rows.update({r["path"]: r for r in RecordingDownloader.records})
    with open(manifest_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda r: r["path"]))
    print(f"{len(RecordingDownloader.records)} new images, manifest: {manifest_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
