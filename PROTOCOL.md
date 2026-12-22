# Teaching Itself — Experimental Protocol

## Pilot experiment

Pilot seed: 2026

- 80 acquired training labels
- 20 acquired development labels
- 59,900 unlabelled images
- No test labels used for tuning

## Selected training configuration

- Model: Three-block CNN (32, 64, 128 channels)
- Parameters: 94,186
- Initialization: Random
- Training updates: 500
- Batch size: 64
- Learning rate: 0.001
- Learning rate decay: Cosine schedule
- Loss: Cross-entropy for supervised training
- Pretrained weights: None

## Justification

The 500-update and 1000-update pilot configurations
both achieved 80% development accuracy.

The 500-update configuration achieved lower final
development loss and required 54.1% less training time.

The 500-update configuration was therefore selected
without accessing test accuracy.

## Final experiment

- Proposed final seeds: 101, 137, 173
- 100 acquired training labels per seed
- 59,900 unlabelled images
- Label-free stopping
- Maximum of 8 self-training rounds

The remaining experimental settings will be finalized
before any final hidden-label evaluation.

## Student training strategy ablation

The same 5,000 confidence-selected pseudo-labels will be
used for all pseudo-labelled student configurations.

Each student receives 500 optimizer updates and the same
training seed.

### Hypotheses

- Fresh initialization may reduce the inheritance of
  teacher errors.
- Warm initialization may preserve useful learned features.
- Strong augmentation may improve generalization.
- Reduced pseudo-label weighting may limit the influence
  of incorrect pseudo-labels.
- Supervised-only retraining determines whether observed
  gains are caused simply by additional training.

### Selection rule

The default student configuration is fresh initialization,
strong pseudo-label augmentation and pseudo-label weight 0.5.

An alternative will replace the default only if it achieves
at least the same development accuracy and reduces development
cross-entropy by at least 0.05.

If multiple alternatives qualify, select the one with the
lowest development cross-entropy.

This comparison uses only the acquired development labels.
Hidden pool labels and test labels remain inaccessible.

## Student training configuration selected

The predefined pilot selection rule selected
warm initialization with strong pseudo-label augmentation
and pseudo-label loss weight 0.5.

Compared with fresh initialization:

- Development accuracy: 70% to 75%
- Development loss: 1.0209 to 0.8992

All final student experiments will use this configuration.

The supervised-only control will also continue from
its preceding model, ensuring comparable initialization
and optimizer update budgets.



## Final Experimental Design

The final experiment uses seeds 101, 137 and 173, with 100 class-balanced acquired labels per seed and 59,900 unlabelled images. All initial models are trained from random initialization without pretrained weights.

The supervised pilot informed the selection of 500 optimizer updates. Student training uses warm-start initialization, strong augmentation for pseudo-labelled images, and a pseudo-label loss weight of 0.5. These settings are retained across the final verification comparisons.

### Verification comparison

Random selection, confidence, margin, entropy, augmentation agreement and ensemble agreement are compared with and without class caps. A supervised-only retraining control is included.

All verification methods accept 5,000 pseudo-labels in Round 1. The proposed multi-round method is augmentation agreement with class caps. Acceptance increases by 5,000 images per subsequent round.

### Stopping rule

Self-training has a maximum of eight rounds. Training stops when fewer than 2% of predictions across the fixed unlabelled pool change for two consecutive rounds, or when the maximum number of rounds is reached.

The last student is retained without selecting checkpoints based on test accuracy.

### Hypotheses

- Random selection is expected to accept comparatively more incorrect pseudo-labels.
- Confidence, margin and entropy are expected to improve pseudo-label quality.
- Augmentation and ensemble agreement are expected to reduce unstable predictions.
- Class caps are expected to reduce class imbalance, although they may require accepting lower-confidence examples.
- A confidence threshold of 0.00 is expected to provide maximum coverage but introduce more noise.
- A threshold of 0.80 is expected to provide a better balance between coverage and reliability.
- A threshold of 0.95 is expected to improve pseudo-label reliability but may reduce coverage and increase class imbalance.

### Evaluation restrictions

Withheld labels and test labels must not be used for training, filtering, stopping or hyperparameter selection. All final training decisions and checkpoints will be frozen before evaluation.

Final numerical comparisons will report results across all three seeds, including negative results, with the mean and standard deviation.