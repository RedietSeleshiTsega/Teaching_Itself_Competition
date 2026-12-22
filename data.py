import gzip
import struct
from pathlib import Path

import torch


DATA_DIR = Path(__file__).resolve().parent / "data/FashionMNIST/raw"

NUM_CLASSES = 10
LABELS_PER_CLASS = 10
PILOT_SEED = 2026


def read_idx(filename):
    path = DATA_DIR / filename

    if not path.exists():
        path = DATA_DIR / f"{filename}.gz"

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {filename}"
        )

    opener = gzip.open if path.suffix == ".gz" else open

    with opener(path, "rb") as file:
        magic, count = struct.unpack(">II", file.read(8))

        if magic == 2051:
            height, width = struct.unpack(">II", file.read(8))
            shape = (count, height, width)

        elif magic == 2049:
            shape = (count,)

        else:
            raise ValueError(f"Invalid IDX magic number: {magic}")

        data = torch.frombuffer(
            bytearray(file.read()),
            dtype=torch.uint8
        ).clone()

    return data.reshape(shape)


def acquire_labels(seed, pilot=False):
    images = read_idx("train-images-idx3-ubyte")
    labels = read_idx("train-labels-idx1-ubyte")

    generator = torch.Generator().manual_seed(seed)

    train_ids = []
    validation_ids = []

    for class_id in range(NUM_CLASSES):
        class_ids = torch.where(labels == class_id)[0]

        permutation = torch.randperm(
            len(class_ids),
            generator=generator
        )

        selected = class_ids[permutation[:LABELS_PER_CLASS]]

        if pilot:
            train_ids.extend(selected[:8].tolist())
            validation_ids.extend(selected[8:].tolist())
        else:
            train_ids.extend(selected.tolist())

    train_ids = torch.tensor(train_ids, dtype=torch.long)

    validation_ids = torch.tensor(
        validation_ids,
        dtype=torch.long
    )

    acquired_ids = torch.cat([train_ids, validation_ids])

    pool_mask = torch.ones(len(images), dtype=torch.bool)
    pool_mask[acquired_ids] = False

    pool_ids = torch.where(pool_mask)[0]

    return {
        "train_images": images[train_ids],
        "train_labels": labels[train_ids].long(),
        "validation_images": images[validation_ids],
        "validation_labels": labels[validation_ids].long(),
        "pool_ids": pool_ids
    }


if __name__ == "__main__":

    data = acquire_labels(PILOT_SEED, pilot=True)

    print("Pilot dataset")
    print("Training images:", data["train_images"].shape)
    print("Validation images:", data["validation_images"].shape)
    print("Unlabelled pool:", len(data["pool_ids"]))

    print(
        "Training class distribution:",
        torch.bincount(data["train_labels"], minlength=10)
    )

    print(
        "Validation class distribution:",
        torch.bincount(data["validation_labels"], minlength=10)
    )