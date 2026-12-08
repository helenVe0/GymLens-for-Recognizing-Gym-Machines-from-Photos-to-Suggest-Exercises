# GymLens: Recognizing Gym Machines from Photos to Suggest Exercises

GymLens is an image-classification project: take a photo of a gym machine, and the model recognizes the machine and suggests exercises you can do on it.

## Classes

All classes, their search queries for scraping and their exercise suggestions are defined in [`classes.json`](classes.json). This file is the single source of truth: folder names in `data/` must match its keys exactly.

| Class                   | Machine                            | Test images | Train + val images         |
| ----------------------- | ---------------------------------- | ----------: | -------------------------: |
| `assisted_dip_chin`     | Assisted Dip / Chin-Up             |        4 ⚠️ |                        104 |
| `chest_press`           | Chest Press                        |        5 ⚠️ |                         50 |
| `glute_hamstring`       | Glute / Hamstring Machine          |          15 |                         61 |
| `grip_forearm`          | Grip / Forearm Machine             |          15 |                         28 |
| `hip_abductor_adductor` | Hip Abductor / Adductor            |        4 ⚠️ |                         80 |
| `lat_pulldown`          | Lat Pulldown                       |          16 |                         48 |
| `leg_extension`         | Leg Extension                      |        5 ⚠️ |                         41 |
| `leg_press`             | Leg Press                          |        3 ⚠️ |                         49 |
| `seated_leg_curl`       | Seated Leg Curl                    |        4 ⚠️ |                         87 |
| `seated_row`            | Seated Row                         |          19 |                         83 |
| `shoulder_press`        | Shoulder Press                     |        3 ⚠️ |                        106 |
| `treadmill`             | Treadmill (incl. curved treadmill) |          15 |                        150 |
| `vertical_climber`      | Vertical Climber                   |          15 |                         54 |
| **Total**               |                                    |     **123** |                    **941** |

⚠️ = fewer than 10 test images; results for these classes are not very reliable.
Train + val = images left after `prepare_data.py` drops duplicates (Drive data of 2026-12-07); about 20% of them are used for validation.

## Data

- **Test data:** our own photos from the gym (shared via Google Drive, not in this repo).
- **Training data:** a starter set of openly licensed photos (Wikimedia Commons, Flickr, Roboflow Universe, DVIDS), documented in [`manifest.csv`](manifest.csv) with source, creator and license for each image, plus images scraped with [`crawler.py`](crawler.py).
- **Phone photos (`scraped_phone/`, added 2026-12-07):** 238 phone photos of real machines in gyms and warehouses, from used-equipment listings. They were added because a model trained only on web photos failed on our gym photos. Their `related_image_group` is the source website, so photos from one seller stay on one side of the split.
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
3. `python tune_baselines.py` (~1 min): tunes the CLIP baselines. The best setting of each is fit on the train split (`runs/<method>/`, scored on the validation split) and on all train+val photos (`runs/final/<method>/`, the final models). The best setting with the smaller ViT-B/32 CLIP is saved the same way as `<method>_vitb32/`, to show how much the larger CLIP helps.
   - **Zero-shot CLIP** needs no training. Tuned: CLIP model and prompt set.
   - **CLIP + kNN**. Tuned: CLIP model, k, and vote weighting.
   - **CLIP + linear regression** (ridge least squares on one-hot labels). Tuned: CLIP model, penalty strength, and class weighting.

   `train_baselines.py` is a quick version without cross-validation that picks settings on the single validation split. It writes to `runs/untuned/`.
4. `python tune_resnet.py` (~22 min on two GPUs): grid search for ResNet-50 over learning rate, epochs, image size and class weighting. Results go to `runs/tune/`.
5. `python train_resnet.py` (~1 min): trains ResNet-50 with the tuned settings, which are the script's defaults, on the train split and saves the last epoch to `runs/resnet50/model.pt` with its validation scores.
6. `python train_resnet.py --all-data` (~1 min): the final ResNet-50, trained the same way on all train+val photos, saved to `runs/final/resnet50/model.pt`.

The final models use the validation photos for training too (25% more data); there is nothing left to choose on them once the settings are tuned. Steps 3 and 4 use 5-fold cross-validation over all train+val photos, because the 188-photo validation split is too small to compare settings. The folds are stratified by class, keep related photos together, and are the same for every method. Results and model files go to `runs/` (git-ignored), and none of these steps touches the test set. Pick a GPU with e.g. `CUDA_VISIBLE_DEVICES=1 python train_resnet.py`.

## Evaluation

Because the number of test images differs per class, we report **macro-F1** and **balanced accuracy** alongside plain accuracy, plus per-class metrics and a confusion matrix.

```bash
python evaluate.py                             # final models (runs/final/) on the test set, ~1 min
python evaluate.py --models runs --split val   # check: train-split models on the validation split
```

Run it on the test set only once, after the models and settings are final: the test photos must not be used to choose anything. Every score comes with a 95% bootstrap interval, and each baseline is compared with ResNet-50 on the same resamples. The test set is small (3–19 photos per class), so a difference whose interval includes 0 is not a reliable difference. The test set was first used on 2026-12-07 (results kept in `runs/v1_20261206/eval/test/`). The phone photos were added after that, so the re-run with them (`python evaluate.py --out runs/eval/test_posthoc_20261208`) is post-hoc and must be reported as such. Results go to `runs/eval/test/` by default: `summary.csv`, `per_class_f1.csv`, `metrics.json`, and per model `per_class.csv`, `confusion.csv` and `predictions.csv`.

### ResNet-50 two-view evaluation

Center crop is the default. To evaluate the same checkpoint with two views, average the class probabilities from the center crop and an aspect-ratio-preserving full frame padded to the checkpoint's input size. This uses two forward passes per photo. CLIP keeps its usual preprocessing.

```bash
python evaluate.py --models runs --split val --resnet-views center-and-full
# Recheck on the previously reviewed test photos after choosing a mode on validation
python evaluate.py --resnet-views center-and-full
```

Two-view reports go to `runs/eval/<split>_resnet_two_view/` by default. The report records the ResNet-50 view mode in `metrics.json`.

The comparison below uses the saved Dec 7 splits and checkpoints, run on CPU. The validation checkpoint was fit on 753 photos. The test checkpoint was fit on all 941 train and validation photos. The two-view method was selected on validation, and the test recheck is post-hoc.

| Split | Photos | Center top-1 | Two-view top-1 | Center macro-F1 | Two-view macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 188 | 82.4% (155) | 85.1% (160) | 0.775 | 0.806 |
| Previously reviewed test | 123 | 78.0% (96) | 82.1% (101) | 0.716 | 0.762 |

Center-crop CPU predictions differed from the prior CUDA runs on one photo in each split. On validation, the padded full frame alone scored 81.4%. Using the saved CLIP + ridge predictions to break close ResNet ties yielded no additional correct predictions over two-view averaging. In a frozen-backbone pilot on a 208-photo training subset, raising the minimum crop area from 35% to 70% raised validation top-1 from 77.7% to 78.2%. The original head scored 82.4%, so the training crop settings stay in place.
