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