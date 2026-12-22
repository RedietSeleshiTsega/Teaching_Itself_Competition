# Teaching Itself

An experimental investigation of self-training and pseudo-label
verification using Fashion-MNIST.

The project examines whether different verification methods
can improve pseudo-label quality and downstream classification
performance while limiting confirmation bias and class imbalance.

## Dataset

Fashion-MNIST contains 60,000 training images and 10,000 test
images across 10 clothing categories.

The dataset is stored locally in:

data/FashionMNIST/raw/

The dataset is excluded from Git to avoid committing large files.
Download the Fashion-MNIST IDX files from the official dataset
repository and place them in the directory above.

## Implementation

- Python
- PyTorch
- Custom CNN architecture
- Randomly initialized weights
- Manually implemented self-training and verification methods

No pretrained weights or ready-made semi-supervised learning
frameworks are used.

## Current development

- Dataset loading and label acquisition
- Custom CNN architecture
- Supervised baseline training

Further experiments and evaluation instructions will be added
as development progresses.