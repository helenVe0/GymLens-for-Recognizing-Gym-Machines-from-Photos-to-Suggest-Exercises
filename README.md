# GymLens: Recognizing Gym Machines from Photos to Suggest Exercises

GymLens is an image-classification project: take a photo of a gym machine, and the model recognizes the machine and suggests exercises you can do on it.

## Classes

All classes, their search queries for scraping and their exercise suggestions are defined in [`classes.json`](classes.json). This file is the single source of truth: folder names in `data/` must match its keys exactly.

| Class                   | Machine                            | Test images | Train images (mixed) | Train images (in-gym) |
| ----------------------- | ---------------------------------- | ----------: | -----------------: | -------------------: |
| `assisted_dip_chin`     | Assisted Dip / Chin-Up             |        4 ⚠️ |                 82 |                   22 |
| `chest_press`           | Chest Press                        |        5 ⚠️ |                 29 |                   21 |
| `glute_hamstring`       | Glute / Hamstring Machine          |          15 |                 54 |                  7 ❌ |
| `grip_forearm`          | Grip / Forearm Machine             |          15 |                 25 |                  3 ❌ |
| `hip_abductor_adductor` | Hip Abductor / Adductor            |        4 ⚠️ |                 69 |                   11 |
| `lat_pulldown`          | Lat Pulldown                       |          16 |                 27 |                   21 |
| `leg_extension`         | Leg Extension                      |        5 ⚠️ |                 20 |                   21 |
| `leg_press`             | Leg Press                          |        3 ⚠️ |                 29 |                   20 |
| `seated_leg_curl`       | Seated Leg Curl                    |        4 ⚠️ |                 62 |                   25 |
| `seated_row`            | Seated Row                         |          19 |                 71 |                   12 |
| `shoulder_press`        | Shoulder Press                     |        3 ⚠️ |                 79 |                   27 |
| `treadmill`             | Treadmill (incl. curved treadmill) |          15 |                107 |                   43 |
| `vertical_climber`      | Vertical Climber                   |          15 |                 49 |                  5 ❌ |
| **Total**               |                                    |     **123** |            **703** |              **238** |

⚠️ = fewer than 10 test images; results for these classes are not very reliable.
❌ = fewer than 10 in-gym photos; these classes need our own photos from a third gym.
**Mixed:** the team's starter set ([`manifests/gym_machine_photos.csv`](manifests/gym_machine_photos.csv)) plus Bing-scraped images, checked by hand: product shots, renders, people exercising and some gym photos.
**In-gym:** Bing-scraped phone photos of empty machines in gyms, warehouses and used-equipment listings, matching the style of the test photos ([`manifests/scraped_phone.csv`](manifests/scraped_phone.csv)).

## Data

- **Test data:** our own photos from the gym (shared via Google Drive, not in this repo).
- **Training data:** a starter set of openly licensed photos (Wikimedia Commons, Flickr, Roboflow Universe, DVIDS), documented in [`manifests/gym_machine_photos.csv`](manifests/gym_machine_photos.csv) with source, creator and license for each image, plus images scraped with [`crawler.py`](crawler.py). The phone photos of empty machines (`scraped_phone/`) are documented in [`manifests/scraped_phone.csv`](manifests/scraped_phone.csv) with query and source URL for each image.
- Images are not stored in git. Put them locally under in our google folder.
- Multiple views of the same machine must stay in the same split to avoid data leakage.

## Setup

```bash
bash setup_env.sh            # creates .venv with Python 3.12 (uses uv if installed, else pip)
source .venv/bin/activate
```

`setup_env.sh` installs PyTorch with CUDA 12.8 when an NVIDIA GPU is found (needed for Blackwell / RTX 50xx GPUs, driver ≥ 570), the default build on macOS (Apple GPU via MPS) and the CPU build otherwise, then everything in [`requirements.txt`](requirements.txt).

## Training

1. Download the **Training Data** and **Testing Data** folders from our Google Drive as zips and put them in `data/` (names starting with `Training Data` / `Testing Data`).
2. `python prepare_data.py`: unzips into `data/train/` and `data/test/` and writes the split to `data/splits/train_val.csv`. About 20% of the images go to validation, stratified by class. Related views (`related_image_group` in the manifest) and near-duplicates stay on the same side. Exact duplicates and copies of test photos are dropped. Folders that are not in `classes.json` are skipped.
3. `python train_baselines.py`: CLIP baselines.
   - **Zero-shot CLIP** needs no training.
   - **CLIP + kNN**: k is chosen on validation.
   - **CLIP + linear regression**: ridge least squares on one-hot labels, with the penalty chosen on validation.
4. `python train_resnet.py`: fine-tunes the ImageNet ResNet-50. The epoch with the best validation macro-F1 is saved to `runs/resnet50/best.pt`.

Results and model files go to `runs/` (git-ignored). Validation is used only to choose settings and epochs; none of these steps touches the test set. Pick a GPU with e.g. `CUDA_VISIBLE_DEVICES=1 python train_resnet.py`.

## Evaluation

Because the number of test images differs per class, we report **macro-F1** and **balanced accuracy** alongside plain accuracy, plus per-class metrics and a confusion matrix.
