# RAWLoopNet

RAWLoopNet learns a **RAW → RGB → RAW** loop from paired Bayer RAW and RGB images. The forward image signal processor (ISP) renders a color image. The inverse ISP takes that rendering as input and reconstructs the original sensor mosaic. During joint training, the model compares both outputs with their respective ground truths.

Each branch estimates focal length, aperture (f-number), exposure time, and ISO sensitivity. A frozen ResNet-50 and four image statistics (brightness, contrast, edge strength, and saturation) provide features for the estimator. The predicted settings, white balance, and camera color matrix condition the local and global image processing networks.

| Goal | Entry point |
| --- | --- |
| Train both directions together or export paired predictions | [`models/paramisp_joint.py`](models/paramisp_joint.py) |
| Train a single branch with the optical parameter estimator | [`models/Paramisp_Myself.py`](models/Paramisp_Myself.py) |
| Train or evaluate a single direction using recorded camera settings | [`models/paramisp.py`](models/paramisp.py) |

## Installation

The reference environment is Ubuntu 20.04, Python 3.10, and PyTorch 1.12.1. Run the examples from the repository root. The training scripts use PyTorch Lightning 1.6.5 and detect visible CUDA devices.

```bash
git clone https://github.com/chenyan-bai/RAWLoopNet.git
cd RAWLoopNet
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install "pip<24.1"
python -m pip install torch==1.12.1 torchvision==0.13.1
python -m pip install -r requirements.txt
python -m models.paramisp_joint --help
```

If your GPU requires a specific CUDA build, choose the corresponding PyTorch and torchvision wheels in the installation step. The optical parameter estimator uses pretrained ResNet-50 weights. Torchvision downloads them on first use unless they are already cached.

The repository includes split lists. You need to supply the paired images and metadata. No trained RAWLoopNet checkpoints or dataset conversion scripts are included.

## Prepare the data

### 1. Set the dataset roots

Edit the `os.environ` assignments near the top of [`data/modules.py`](data/modules.py). They overwrite values exported by the shell. For example, if your Nikon sample folders are under `/datasets/RAISE`, set the following value in that file.

```python
os.environ["RAISE_PATCHSET_DIR"] = "/datasets/RAISE"
```

Each line in [`data/datalist/`](data/datalist/) names one sample directory relative to the corresponding root. The table lists the files the loaders actually read and their entry counts.

| `--camera` | Dataset root | Training | Validation | Test |
| --- | --- | --- | --- | --- |
| `D7000` | `RAISE_PATCHSET_DIR` | `nikonD7000.txt` (4,102) | `D7000.val.txt` (200) | `D7000.test.txt` (500) |
| `D90` | `RAISE_PATCHSET_DIR` | `nikonD90.txt` (1,775) | `D90.val.txt` (100) | `D90.test.txt` (400) |
| `D40` | `RAISE_PATCHSET_DIR` | `nikonD40.txt` (50) | `D40.test.txt` (26) | `D40.test.txt` (26) |
| `S7` | `S7ISP_PATCHSET_DIR` | `S7.train.txt` (150) | `S7.val.txt` (20) | `S7.test.txt` (50) |

**Split caveats.** D40 uses the same 26 samples for validation and testing. Create a separate validation split before reporting independent test results. The loaders also map `A7R3` to `A7R2.*.txt` under `REALBLURSRC_PATCHSET_DIR`. This camera is outside the default list, and its test list includes training and validation IDs. Check the mapping and split before using it.

### 2. Check a sample directory

The first entry in `nikonD7000.txt` illustrates the expected layout. The image basenames are examples.

```text
/datasets/RAISE/
└── rf98ca875t/
    ├── rf98ca875t.NEF
    ├── rf98ca875t.tif
    ├── metadata.pt
    └── extra.yml
```

- **Image pair.** Provide a Nikon NEF and exactly one matching TIFF per Nikon sample. The S7 loader reads DNG files for `SM-G935F` and expects one JPEG for sample IDs beginning with `2016`.
- **`metadata.pt`.** Save a PyTorch dictionary with `image_size`, `bayer_pattern`, `black_level`, `white_level`, `white_balance`, `camera_matrix`, and `camera_name`. Store the image size as `(height, width)`. The loader expects a 2 × 2 Bayer pattern and a 3 × 3 color matrix.
- **`extra.yml`.** Supply `focal_length`, `f_number`, `exposure_time`, `BNI` (ISO), and `orientation`. The loader substitutes zeros for all four settings when this file is missing. Those zeros become training targets, so include the measured values when training the estimator.

An example `extra.yml` for a 50 mm lens at f/2.8, 1/125 s, and ISO 400 is shown below. Replace these values with the settings for each exposure.

```yaml
focal_length: 50
f_number: "2.8"
exposure_time: "1/125"
BNI: 400
orientation: "Horizontal (normal)"
```

See [`data/utils.py`](data/utils.py) for the metadata and crop logic and [`utils/io.py`](utils/io.py) for the camera-specific image readers.

## Train RAWLoopNet

### Joint training

Start with one camera and a short run to check the data pipeline.

```bash
python -m models.paramisp_joint -o d7000-check train \
  --camera D7000 --max-epochs 1 --num-samples 8
```

The sample limit applies to training. Validation still uses the full validation list with five crops per image. For a longer run, use a fresh output directory.

```bash
python -m models.paramisp_joint -o d7000-loop train \
  --camera D7000 --max-epochs 100
```

Use `--camera D7000,D90` to train on multiple cameras. Put global options such as `-o` (run name), `-O` (output root), and `-j` (data loader workers) before the subcommand. Put training options after `train`.

| Joint training option | Default | Meaning |
| --- | --- | --- |
| `--crop-size` | 448 | Side length of a random square crop in pixels |
| `--batch-size` | 1 | Samples per batch |
| `--num-samples` | 1,024 | Samples per camera per epoch |
| `--lr` | 0.0001 | Initial AdamW learning rate |
| `--lr-step`, `--lr-gamma` | 10, 0.8 | Multiply the learning rate by 0.8 every 10 epochs |
| `--early-stop` | 100 | Patience for improvement in mean validation PSNR |

Each branch minimizes an L1 image loss after removing a two-pixel border, plus 0.1 times the mean squared error of the normalized camera settings. Joint training sums the two branch losses.

### Optional branch initialization

Train the forward and inverse branches separately with `models.Paramisp_Myself`. The module name is case-sensitive. The default direction is RAW to RGB. Place `--inverse` before `train` for RGB to RAW.

```bash
python -m models.Paramisp_Myself -o d7000-fwd train --camera D7000 --max-epochs 100
python -m models.Paramisp_Myself -o d7000-inv --inverse train --camera D7000 --max-epochs 100

python -m models.paramisp_joint -o d7000-initialized train --camera D7000 \
  --pisp-fwd runs/d7000-fwd/checkpoints/final.ckpt \
  --pisp-inv runs/d7000-inv/checkpoints/final.ckpt \
  --max-epochs 100
```

The joint model loads each branch's state dictionary strictly. Checkpoints from `models.paramisp` have different optical embedding layers and lack the parameter estimator.

### Monitor and resume

By default, each run writes TensorBoard events to `runs/<name>/train/` and checkpoints to `runs/<name>/checkpoints/`. Joint validation logs PSNR and SSIM for both the rendered RGB and reconstructed RAW. The `best_raw-*`, `best_rgb-*`, and `best_avg-*` checkpoints track RAW PSNR, RGB PSNR, and their arithmetic mean, respectively.

```bash
tensorboard --logdir runs
```

To continue a joint run, pass the path to an existing joint checkpoint. Adjust the epoch limit to the desired total.

```bash
python -m models.paramisp_joint -o d7000-loop train --camera D7000 \
  --resume runs/d7000-loop/checkpoints/last.ckpt --max-epochs 150
```

## Evaluation and prediction

### Export joint predictions

Set `save_root` in `ParamISPJointly.predict_step` in [`models/paramisp_joint.py`](models/paramisp_joint.py) to a writable directory. The script uses this path for images independently of `-o`. Use an existing run directory and an explicit checkpoint path.

```bash
python -m models.paramisp_joint -o d7000-loop predict \
  --camera D7000 --ckpt runs/d7000-loop/checkpoints/final.ckpt
```

Prediction reads paired samples from the test list for the first requested camera. It writes PNGs under `estimated_raw/`, `gt_raw/`, `estimated_rgb/`, and `gt_rgb/`, each grouped by camera. These are 8-bit previews. The prediction loader currently ignores the selected index list, so plan for the entire test split.

### Evaluate the single-direction baseline

The baseline in [`models/paramisp.py`](models/paramisp.py) uses recorded camera settings. For example, train and evaluate the inverse ISP with the same run name.

```bash
python -m models.paramisp -o d7000-baseline --inverse train --camera D7000 --max-epochs 100
python -m models.paramisp -o d7000-baseline --inverse test --camera D7000 --ckpt final
```

Here `--ckpt final` resolves to `runs/d7000-baseline/checkpoints/final.ckpt`. The single-direction parser appends the extension. Testing uses five 1024 × 1024 crops per image and reports L1, PSNR, SSIM, and MS-SSIM in `runs/d7000-baseline/test/final/` as CSV and YAML files.

For inverse prediction, first edit `out_path` in `ParamISP.predict_step` in [`models/paramisp.py`](models/paramisp.py). The script saves 16-bit TIFFs of the demosaiced reference and the reconstructed RAW, cropped to at most 1024 × 1024 pixels.

```bash
python -m models.paramisp -o d7000-baseline --inverse predict --camera D7000 --ckpt final
```

### Known limitations

- **Joint testing.** `ParamISPJointly.test_step` expects three outputs, while `forward` returns two. Use the joint validation metrics for monitoring. The joint `test` path needs a code change before it can report held-out results.
- **Standalone optical estimator.** In `models/Paramisp_Myself.py`, `test_step` calls `.clip()` on the tuple returned by `forward`. The prediction metadata writer also indexes the batch dimension as if it contained the four settings. Use this module for branch training and the joint entry point for paired image export.
