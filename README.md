# Teaching Itself: When Does Self-Training Help?

A controlled Fashion-MNIST study of pseudo-label verification and iterative
self-training, starting with only 100 acquired labels.

**Research question:** Can a model improve by training on its own verified
predictions, and do different verification strategies prevent error accumulation?

## Main finding

The prespecified augmentation-agreement method with a class cap reaches
**72.71% ± 0.41 percentage points** test accuracy after eight rounds, improving
over the initial teacher by 3.48 percentage points. It exceeds the matched
supervised-only retraining control in all three seeds (paired difference:
+1.71 ± 1.92 percentage points). Three seeds are insufficient for a strong
statistical-significance claim.

| Method | Round | Test accuracy (mean ± sample SD) | Change from R0 |
|---|---:|---:|---:|
| Initial supervised teacher | 0 | 69.23 ± 0.93% | — |
| Augmentation agreement + class cap | 8 | **72.71 ± 0.41%** | +3.48 pp |
| Supervised-only retraining | 8 | 71.00 ± 1.62% | +1.77 pp |
| Confidence + class cap | 8 | 64.12 ± 5.84% | −5.11 pp |
| Confidence | 8 | 59.09 ± 2.53% | −10.14 pp |
| Random pseudo-label selection | 8 | 55.42 ± 4.67% | −13.81 pp |

A positive verification gap alone did not ensure a better student: confidence
selection initially had a +28.70 pp gap, yet its test accuracy declined by
Round 8. Threshold-only experiments also degraded across three rounds.
These are descriptive findings under this protocol, not general guarantees.

## Experimental design

- Dataset: Fashion-MNIST (60,000 training and 10,000 independent test images;
  ten clothing classes).
- Acquired labels: 100 per final seed, balanced at ten per class. The remaining
  59,900 training images form the unlabelled pool.
- Pilot: seed 2026, 80 acquired fitting labels and 20 development labels;
  compare training budgets and student training strategies without test labels.
- Final seeds: 101, 137, 173. All 100 acquired labels train the final models.
- CNN: three custom convolutional blocks (32, 64, 128 channels), batch
  normalization, max pooling, global average pooling and a ten-class head.
  Trainable parameters: 94,186; no pretrained weights.
- Training: 500 optimizer updates, batch size 64, AdamW, initial learning rate
  0.001, cosine decay; warm-start students with a fresh optimizer, manually
  implemented augmentation and cross-entropy. Pseudo-label loss weight: 0.5.
- Round 1: six filters (random, confidence, margin, entropy, augmentation
  agreement, ensemble agreement), each with and without the class cap.
  Every pseudo-label filter accepts 5,000 examples. Ensemble agreement trains
  two extra randomly initialized supervised teachers; its extra cost is recorded.
- Multi-round comparison: augmentation agreement + cap, confidence, confidence +
  cap, random and supervised-only. Accepted counts grow by 5,000 per round.
  The requested cap is 1.25 times the balanced per-class quota, rounded up;
  it is relaxed only when needed to match the acceptance budget.
- Stopping: stop the proposed method after fewer than 2% of fixed-pool
  predictions change for two consecutive rounds, or after eight rounds.
  Matched controls follow that seed's horizon. All three seeds reached the
  eight-round limit; the stability criterion was not satisfied.
- Failure case: confidence thresholds 0.00, 0.80 and 0.95, each for three rounds.
  Thresholds alone vary; the resulting number of accepted predictions may differ.

### The self-training loop

```text
teacher = train(acquired_real_labels)
for round in 1..8:
    predictions = teacher.predict(unlabelled_pool)  # GENERATE
    selected = verify(predictions)                  # VERIFY
    committed = save(selected IDs and hard labels)  # COMMIT
    student = train(real labels + committed labels) # DISTILL
    teacher = student
    if prediction stability criterion is met: stop
```

The acquired labels remain available in every round. Selected targets come
from the current teacher, not from withheld labels. Confidence-only, random
pseudo-label and supervised-only runs are matched controls; the supervised-only
run measures gains from extra optimizer updates without adding pseudo-labels.
An oracle control with extra real withheld labels was not trained, preserving
the assignment's ground-truth quarantine rule.

## Evaluation and reproducibility

- The model uses only its available labels and predictions to train, filter,
  and stop. Neither withheld pool labels nor test labels guide those decisions.
- Training is frozen before evaluation. The recorded run contains **554
  SHA-256 source/artifact hashes**. The independent evaluator verifies the
  manifest before reading withheld labels. It measures 174 frozen model
  checkpoints across all final comparison configurations (three initial
  teachers and 171 subsequent student/control runs).
- Verification gap (pp) = correctness of the committed pseudo-labels minus
  correctness of the teacher's predictions across the entire unlabelled pool.
  Test accuracy is measured separately on the 10,000-image test set.
- Class distributions, acceptance counts, calibration, per-class accuracy,
  error persistence and confidence increases on wrong targets are recorded.
- Results are reported as mean ± sample standard deviation over three seeds.
  Undefined pseudo-label metrics for supervised-only models are not zero.

### Repository structure

```text
data.py                          IDX data loader and label acquisition
model.py                         Custom CNN
train.py                         Supervised and student training
filters.py                       Custom verification scores and class cap
experiment.py                    Self-training, controls, threshold study, freeze
runtime.py                       Device and persistent output configuration
evaluate.py                      Independent frozen-model measurement
Teaching_Itself_Analysis.ipynb   Reproducible figures and analysis tables
PROTOCOL.md                      Prespecified experimental decisions
results/                         Earlier CPU pilot/backup evidence (not final)
gpu_runs/tesla_t4/
    results/final/               Final GPU plan, metadata and frozen manifest
    evaluation/                  Per-seed records and three-seed summaries
    figures/                     Reproducible plots (PNG and PDF)
```

Final numerical evidence:
[summary.csv](gpu_runs/tesla_t4/evaluation/summary.csv) and
[per-seed results](gpu_runs/tesla_t4/evaluation/per_seed_results.csv).
The notebook reads these files; it does not retrain or access dataset labels.

### 1. Prepare the dataset and environment

Install a device-compatible PyTorch from the
[official installation selector](https://pytorch.org/get-started/locally/).
No semi-supervised learning frameworks, torchvision dataset loaders, pretrained
weights or high-level training libraries are used.

```powershell
python -m pip install -r requirements.txt
python -m pip install ipykernel
```

Download the four IDX files from the official
[Fashion-MNIST repository](https://github.com/zalandoresearch/fashion-mnist)
and place them under `data/FashionMNIST/raw/`. Either the compressed (.gz)
or uncompressed IDX form is supported:

- `train-images-idx3-ubyte.gz`
- `train-labels-idx1-ubyte.gz`
- `t10k-images-idx3-ubyte.gz`
- `t10k-labels-idx1-ubyte.gz`

```powershell
python data.py
python model.py
python filters.py
```

The reported final run used Colab's NVIDIA Tesla T4 with PyTorch
2.14.1+cu130. The CPU and GPU runs are intentionally stored separately.
Deterministic algorithms and fixed seeds are used, but hardware and versions
can produce numerical differences.

### 2. Reproduce training from a fresh output directory

Choose a **new** run directory; do not overwrite the archived final results.
The environment variables below select the device explicitly and keep outputs
separate from the source directory.

Windows PowerShell (choose `"cpu"` on a CPU-only machine):

```powershell
$env:TEACHING_DEVICE = "cuda"
$env:TEACHING_RUN_DIR = Join-Path (Get-Location).Path "gpu_runs\reproduction"
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
```

On Colab/Linux, set these before executing any training script:

```bash
export TEACHING_DEVICE=cuda
export TEACHING_RUN_DIR=/content/drive/MyDrive/Teaching_Itself_Competition/gpu_runs/reproduction
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

After mounting Drive and copying the data into the required local dataset
directory, run either the full training pipeline:

#### Reproduce the pilot experiments (optional)

The pilot experiments were conducted using seed 2026, with
80 acquired training labels and 20 acquired development labels.

To reproduce the comparison between training budgets:

```bash
python train.py --updates 1000
python train.py --updates 500
```

The 500-update configuration was selected because it achieved
comparable development accuracy with lower development loss
and reduced training time.

To reproduce the student training strategy comparison:

```bash
python experiment.py --pilot
```

The student pilot requires the checkpoint generated by
`python train.py --updates 500`. Both commands must use the
same `TEACHING_RUN_DIR`.

The pilot compares fresh and warm initialization, weak and
strong augmentation, different pseudo-label loss weights,
and supervised-only training.

Warm initialization was selected using the predefined
development-set criterion. However, the development set
contained only 20 images, so the selection has limited
statistical reliability.

Neither hidden pool labels nor test labels were used to
make these decisions.

These pilot experiments are optional when reproducing the
final frozen experimental configuration.

```text
python experiment.py --all-final
```

or the individual resumable stages:

```text
python experiment.py --round-zero
python experiment.py --screen-smoke
python experiment.py --screen
python experiment.py --main
python experiment.py --thresholds
python experiment.py --freeze
```

Then independently evaluate the frozen artifacts:

```text
python evaluate.py
```

For resuming a completed stage, keep the same run directory, source code,
settings and computing environment. Do not run additional training in a frozen
run. A fresh reproduction generates its own freeze manifest.

### 3. Reproduce only the figures

Open `Teaching_Itself_Analysis.ipynb` from the repository root and run all cells.
The notebook loads the committed final evaluation JSON files and writes figures
under `gpu_runs/tesla_t4/figures/`. Neither the dataset nor model checkpoints
are required for this figure-generation step.

### Data and model artifact policy

Large Fashion-MNIST files and model checkpoints are excluded from Git.
The reported checkpoint collection is retained separately in Google Drive.
The repository contains the numerical results and their freeze manifest, not
the complete set of frozen model tensors. To verify all 554 original hashes
and re-evaluate the original models, the corresponding checkpoint collection
and byte-identical frozen sources must also be restored. A clean clone can
instead regenerate a new complete run from the dataset as described above.

## Limitations

Only three independent seeds and one small image dataset were used. The cap
and augmentation strategies do not establish a universal improvement, and a
positive verification gap alone does not ensure downstream accuracy. The
stopping limit was reached before prediction stability, and the study did not
train an extra-real-label oracle. The observations therefore apply to the
tested model, data and training protocol.

## Author

Rediet Seleshi
