# SkinHRNet

This package keeps the working PyTorch flow and data conventions for only
`SkinHRNet` and `SkinHRNet-lite`. The original architecture definitions and
checkpoint parameter names in the Python model source remain unchanged. The
top-level Python files provide the training and inference workflow, and the
notebooks expose the same workflow interactively.

No videos, participant records, model checkpoints, or preprocessed datasets are
included. The user supplies those private assets locally.

## Citation

If you use this work, please cite:

```bibtex
@ARTICLE{11618518,
  author={Traivinidsreesuk, Chetsadaporn and Yodrabum, Nutcha and Winaikosol, Kengkart and Chaikangwan, Irin and Prompattanapakdee, Jiraya and Apichonbancha, Sirin and Phongwuttisak, Nuttiruj and Titijaroonroj, Taravichet},
  journal={IEEE Access},
  title={SkinHRNet: A Deep Learning Framework for Non-Contact Heart Rate Estimation and Arterial--Venous Sufficiency Status Classification From Short Skin Videos},
  year={2026},
  volume={14},
  pages={113085-113127},
  doi={10.1109/ACCESS.2026.3715745}
}
```

## Files

| File | Purpose |
|---|---|
| `model.py` | The two allowed wavelength architectures |
| `module.py` | `TimeDistributed`, required by both architectures |
| `aggregate.py` | The two matching prediction wrappers, preserving `spatial.*` checkpoint keys |
| `classification.py` | The original two-logit `TrueClassifier` and shared PPG cleaning |
| `dataloader.py` | Reads the existing `path`, `hr`, and wavelength-target files |
| `utils.py` | Existing four-fold index behavior, temporal normalization, and video-to-NumPy preprocessing |
| `main_ppgwaves.py` | Training entry point with the existing optimizer, loss, batch, epoch, and early-stop settings |
| `main.py` | Short alias for the training entry point |
| `generate_clean_targets.py` | Generates random-state training signals and fixed validation targets |
| `generate_classifier_data.py` | Produces fold-matched out-of-fold wavelength signals for classifier training |
| `train_classifier.py` | Trains the four subject-wise `TrueClassifier` folds |
| `inference.py` | Classifier-gated inference for raw video or a prepared `.npy` tensor |
| `generate_npy_dataset.py` | Creates `.npy` frame arrays and the index CSV from a private video manifest |
| `generate_index_csv.py` | Creates a subject-wise fold CSV for existing `.npy` arrays |

Only the two requested wavelength architectures and their required classifier
workflow are included; unrelated comparative models are omitted. The notebooks
below use these top-level source files directly.

## Setup

Use Python 3.11 with PyTorch 2.3.1 and torchvision 0.18.1. Install the matching
PyTorch build for your machine, then install the remaining dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.3.1 torchvision==0.18.1
python -m pip install -r requirements.txt
```

The training constructors use the same torchvision ImageNet initialization as
the source models. A first training run may download those initialization
weights. Inference loads the supplied checkpoint without downloading them.

## Docker and notebooks

Build the image from this folder:

```bash
docker build -t skinhrnet .
```

Run Jupyter with the approved private data mounted separately:

```bash
docker run --rm -it --gpus all -p 8888:8888 \
  -v /path/to/private-data:/data \
  skinhrnet
```

Use the token printed by Jupyter in the container logs. Omit `--gpus all` for
CPU-only use. Check notebook outputs and clear them before publishing.

## Data and CSV

The training loader reads a CSV with these columns:

```csv
path,hr,fold
/data/npy/video_000000.npy,72,2
```

`path` points to a NumPy video array shaped `(450, 3, 96, 96)`. `hr` is the
provided heart-rate label used to select wavelength targets. `fold` is the
subject-wise split (`0` through `3`); `-1` marks the reserved holdout or
excluded subjects. The output index does not contain subject identifiers.

The random seed is a reproducibility setting, not a replacement for subject
identity or the fold column. The generator first holds out 20% of included
subjects, rounded up to a whole subject, as fold `-1`; it then assigns the
remaining subjects across folds `0–3`, greedily balancing recording counts.
All recordings from one subject stay together. The default seed is `99`,
matching the original split setting.

For raw video input, create a private manifest with `video_path`, `hr`, and
`subject_id` columns. An optional `include` column accepts true/false values. All recordings for a
subject must use the same value; false subjects are assigned fold `-1`.

```csv
video_path,hr,subject_id,include
/data/videos/recording_a.mp4,72,private-subject-a,true
```

Then generate the NumPy arrays and index CSV:

```bash
python generate_npy_dataset.py \
  --manifest /data/video_manifest.csv \
  --output-dir /data/npy \
  --index-csv /data/index_npy_cfirst.csv \
  --seed 99
```

The generator reads 450 consecutive frames. It starts at frame 0 when the video
path contains `cam`, otherwise it starts at frame 300, matching the dataset
generator. Each frame is resized directly to 96×96, divided by 255, retains
OpenCV's BGR channel order, and is written channel-first as float32. Training
applies temporal-difference normalization through
`VideoDataset(diff_input=True)`. The HR estimate assumes 30 FPS, as in the
training analysis. Subject IDs are used only while assigning folds and are not
written to the generated index CSV.

If the NumPy arrays already exist, create a private metadata CSV with
`path,hr,subject_id` columns, then generate the index without decoding video:

```bash
python generate_index_csv.py \
  --manifest /data/npy_metadata.csv \
  --output-csv /data/index_npy_cfirst.csv \
  --seed 99
```

For an existing final index, make sure it has the `path`, `hr`, and `fold`
columns and that each subject is assigned to exactly one fold. Do not copy
subject identifiers into this public repository.

The training run also needs the existing wavelength target files: training
targets in the directory passed to `--random-wl-path` (filenames end in
`_hr-{hr}.npy`), and one fixed clean target per HR in
the directory passed to `--mock-wavelength-path` for validation. These files
are generated below and are not copied into this repository.

### Generate clean synthetic targets

The actual training loader samples a matching file from
`peridogram_dataset/train` while training, but uses one fixed
`mock_wavelength_{hr}.npy` target per HR during validation. Generate the
separate directories with:

```bash
python generate_clean_targets.py \
  --train-dir /data/peridogram_dataset/train \
  --validation-dir /data/mock_wavelength_norm \
  --hr-range 50 100 \
  --train-state-range 1 40 \
  --validation-state 0
```

The ranges are inclusive examples; choose the HRs and states required for the
dataset. For every training HR/state pair the generator calls
[`neurokit2.ppg_simulate`](https://rpanderson-neurokit2.readthedocs.io/en/latest/functions.html#neurokit2.ppg.ppg_simulate)
for 15 seconds at 60 Hz with `random_state=state`, takes every other sample
(`signal[::2]`) to reach 450 samples at 30 Hz, then calls
`neurokit2.ppg_process(..., sampling_rate=30)` and saves its `PPG_Clean`
signal. The random state controls reproducibility and creates the distinct
training variants; it is not the subject-wise fold seed. Validation uses one
fixed random state per HR. The existing loader supplies a zero target for
`hr == 0`, so no synthetic HR-zero file is generated. The output filenames
retain the loader-compatible pattern `*_state-{state}_hr-{hr}.npy`.

## Train the wavelength model

The defaults retain the current settings: four subject-wise folds, batch size 3,
Adam at `0.0001`, L1 loss, up to 100 epochs, `ReduceLROnPlateau` patience 5,
and early stopping patience 15 with minimum delta `0.0001`.

From this directory:

```bash
python main_ppgwaves.py \
  --model SkinHRNet \
  --csv /data/index_npy_cfirst.csv \
  --random-wl-path /data/peridogram_dataset/train \
  --mock-wavelength-path /data/mock_wavelength_norm \
  --save-prefix /data/checkpoints/SkinHRNet
```

Use `--model SkinHRNet-lite` to train the lite variant. Checkpoints use the
names `SkinHRNet_1_leastloss.pth` through `SkinHRNet_4_leastloss.pth` (or
`SkinHRNet-lite_...`) and are written outside the source files. This stage
trains only the wavelength model. See `notebooks/03_train.ipynb`.

## Train the classifier

The classifier must be trained on signals predicted by the wavelength model.
Generate out-of-fold signals using the wavelength checkpoint that held out each
record's fold. The `-1` holdout is generated using the average of all four
wavelength models, but `train_classifier.py` excludes it from classifier
training. The classifier reproduces the original label mapping: `True` (class 1) when
`hr == 0`, meaning no HR is available; otherwise `False` (class 0). This is
the dataset label, not a clinical diagnosis.

```bash
python generate_classifier_data.py \
  --model SkinHRNet \
  --index-csv /data/index_npy_cfirst.csv \
  --checkpoint-template '/data/checkpoints/SkinHRNet_{fold}_leastloss.pth' \
  --output-dir /data/classifier_signals_SkinHRNet \
  --output-csv /data/classifier_index_SkinHRNet.csv

python train_classifier.py \
  --index-csv /data/classifier_index_SkinHRNet.csv \
  --save-prefix /data/checkpoints/classifier_SkinHRNet
```

This preserves the original two-logit classifier and its fold-oriented
training settings: weighted cross-entropy, Adam at `0.001` with weight decay
`0.00001`, training/validation batch sizes 25/50, up to 150 epochs, and a
reduce-on-plateau scheduler with patience 5. It saves one least-validation-loss
checkpoint per fold, with class weights calculated from each fold's training
labels. See `notebooks/04_train_classifier.ipynb`.

## Inference

Inference requires both a wavelength checkpoint and its matching classifier
checkpoint. For example, use the same fold number for both:

```bash
python inference.py \
  --model SkinHRNet \
  --checkpoint /data/checkpoints/SkinHRNet_1_leastloss.pth \
  --classifier-checkpoint /data/checkpoints/classifier_SkinHRNet_1_leastloss.pth \
  --input /data/input.mp4 \
  --output-csv /data/prediction.csv
```

Pass a prepared `.npy` array shaped `(450, 3, 96, 96)` instead if desired.
Inference applies temporal-difference normalization, predicts and cleans a
450-sample wavelength trace, then classifies that trace. A `True` classification
suppresses the HR estimate; a `False` classification displays HR using the
established 30 FPS Welch settings. The wavelength trace is saved to CSV in
either case. Checkpoints must be supplied separately; none are included. See
`notebooks/05_inference.ipynb`.

## Notebooks

- `notebooks/01_model_inspection.ipynb` displays both model implementations.
- `notebooks/02_generate_dataset.ipynb` creates NumPy arrays and the index CSV.
- `notebooks/03_train.ipynb` trains the wavelength model.
- `notebooks/04_train_classifier.ipynb` generates out-of-fold signals and trains the classifier.
- `notebooks/05_inference.ipynb` runs classifier-gated video or `.npy` inference.

Source videos, frame arrays, labels, manifests, target files, checkpoints, and
generated outputs are not included in this repository. The `.gitignore`
excludes common data, media, and weight files.
