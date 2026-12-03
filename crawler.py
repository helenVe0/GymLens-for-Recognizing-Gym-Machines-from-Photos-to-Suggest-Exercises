import json
import os
from icrawler.builtin import BingImageCrawler

classes = json.load(open("classes.json"))
todo = ["assisted_dip_chin", "glute_hamstring", "grip_forearm", "hip_abductor_adductor",
        "seated_leg_curl", "seated_row", "shoulder_press", "vertical_climber"]

for label in todo:
    out_dir = f"data/raw/{label}"
    os.makedirs(out_dir, exist_ok=True)  # "auto" offset needs the folder to exist
    for q in classes[label]["search_queries"]:
        BingImageCrawler(storage={"root_dir": out_dir}).crawl(
            keyword=q, max_num=50, min_size=(200, 200), file_idx_offset="auto")