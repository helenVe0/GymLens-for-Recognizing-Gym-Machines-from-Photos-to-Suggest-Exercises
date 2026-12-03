# GymLens: Recognizing Gym Machines from Photos to Suggest Exercises

GymLens is an image-classification project: take a photo of a gym machine, and the model recognizes the machine and suggests exercises you can do on it.

## Classes

All classes, their search queries for scraping and their exercise suggestions are defined in [`classes.json`](classes.json). This file is the single source of truth: folder names in `data/` must match its keys exactly.

| Class                   | Machine                            | Test images | Train images (starter set) |
| ----------------------- | ---------------------------------- | ----------: | -------------------------: |
| `assisted_dip_chin`     | Assisted Dip / Chin-Up             |        4 ⚠️ |                          0 |
| `chest_press`           | Chest Press                        |        5 ⚠️ |                         29 |
| `glute_hamstring`       | Glute / Hamstring Machine          |          15 |                          0 |
| `grip_forearm`          | Grip / Forearm Machine             |          15 |                          0 |
| `hip_abductor_adductor` | Hip Abductor / Adductor            |        4 ⚠️ |                          0 |
| `lat_pulldown`          | Lat Pulldown                       |          16 |                         27 |
| `leg_extension`         | Leg Extension                      |        5 ⚠️ |                         20 |
| `leg_press`             | Leg Press                          |        3 ⚠️ |                         29 |
| `seated_leg_curl`       | Seated Leg Curl                    |        4 ⚠️ |                          0 |
| `seated_row`            | Seated Row                         |          19 |                          0 |
| `shoulder_press`        | Shoulder Press                     |        3 ⚠️ |                          0 |
| `treadmill`             | Treadmill (incl. curved treadmill) |          15 |                        107 |
| `vertical_climber`      | Vertical Climber                   |          15 |                          0 |
| **Total**               |                                    |     **123** |                    **212** |

⚠️ = fewer than 10 test images; results for these classes are not very reliable.
Train images come from the team's starter set (`manifest.csv`); the remaining classes still need scraped images.

## Data

- **Test data:** our own photos from the gym (shared via Google Drive, not in this repo).
- **Training data:** a starter set of openly licensed photos (Wikimedia Commons, Flickr, Roboflow Universe, DVIDS), documented in [`manifest.csv`](manifest.csv) with source, creator and license for each image, plus images scraped with [`crawler.py`](crawler.py).
- Images are not stored in git. Put them locally under `data/train/<class>/` and `data/test/<class>/`.
- Multiple views of the same machine must stay in the same split to avoid data leakage.

## Evaluation

Because the number of test images differs per class, we report **macro-F1** and **balanced accuracy** alongside plain accuracy, plus per-class metrics and a confusion matrix.
