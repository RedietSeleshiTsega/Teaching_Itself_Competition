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