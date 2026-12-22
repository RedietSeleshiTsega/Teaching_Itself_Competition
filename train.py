import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import acquire_labels, PILOT_SEED
from model import TeachingCNN
from runtime import (
    DEVICE, RUN_ROOT, synchronize,
    cpu_state_dict, runtime_info
)


ROOT = Path(__file__).resolve().parent

RESULTS_DIR = RUN_ROOT / "results"
CHECKPOINT_DIR = RUN_ROOT / "checkpoints"


def set_seed(seed):

    random.seed(seed)
    torch.manual_seed(seed)

    torch.use_deterministic_algorithms(True)


def prepare_images(images):

    return images.unsqueeze(1).float() / 255.0


def augment_batch(images, generator, strong=False):

    images = prepare_images(images)
    batch_size = images.shape[0]

    # Random horizontal flipping
    flip_mask = torch.rand(
        batch_size,
        generator=generator
    ) < 0.5

    images[flip_mask] = torch.flip(
        images[flip_mask],
        dims=[3]
    )

    # Different augmentation strengths
    max_rotation = 15 if strong else 8
    max_shift = 3 if strong else 2

    # Random rotation angles
    angles = (
        torch.rand(batch_size, generator=generator) * 2 - 1
    ) * max_rotation

    angles = torch.deg2rad(angles)

    # Random translations
    shift_x = (
        torch.rand(batch_size, generator=generator) * 2 - 1
    ) * max_shift

    shift_y = (
        torch.rand(batch_size, generator=generator) * 2 - 1
    ) * max_shift

    # Create transformation matrices
    theta = torch.zeros(batch_size, 2, 3)

    theta[:, 0, 0] = torch.cos(angles)
    theta[:, 0, 1] = -torch.sin(angles)
    theta[:, 1, 0] = torch.sin(angles)
    theta[:, 1, 1] = torch.cos(angles)

    theta[:, 0, 2] = shift_x * 2 / 28
    theta[:, 1, 2] = shift_y * 2 / 28

    grid = F.affine_grid(
        theta,
        images.size(),
        align_corners=False
    )

    images = F.grid_sample(
        images,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False
    )

    # Random square erasing for pseudo-labelled images
    if strong:

        for i in range(batch_size):

            if torch.rand(1, generator=generator).item() < 0.5:

                size = int(torch.randint(
                    3, 7, (1,), generator=generator
                ).item())

                x = int(torch.randint(
                    0, 29 - size, (1,),
                    generator=generator
                ).item())

                y = int(torch.randint(
                    0, 29 - size, (1,),
                    generator=generator
                ).item())

                images[i, :, y:y + size, x:x + size] = 0

    return images


@torch.no_grad()
def evaluate(model, images, labels):

    model.eval()

    logits = model(prepare_images(images).to(DEVICE))
    labels = labels.to(DEVICE)

    loss = F.cross_entropy(logits, labels).item()

    predictions = logits.argmax(dim=1)

    accuracy = (
        predictions == labels
    ).float().mean().item()

    return loss, accuracy


def train_supervised(
    images,
    labels,
    seed,
    updates=1000,
    batch_size=64,
    learning_rate=0.001,
    validation_images=None,
    validation_labels=None,
    initial_model=None
):

    set_seed(seed)

    model = TeachingCNN()

    # Optionally continue from the preceding model.
    # The optimizer will still be initialized afresh.
    if initial_model is not None:
        model.load_state_dict(initial_model.state_dict())

    model = model.to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=updates,
        eta_min=0.00001
    )

    criterion = nn.CrossEntropyLoss()

    sample_generator = torch.Generator().manual_seed(seed + 1)
    augmentation_generator = torch.Generator().manual_seed(seed + 2)

    history = []
    running_loss = 0.0
    interval_count = 0

    synchronize()
    start_time = time.perf_counter()

    for update in range(1, updates + 1):

        model.train()

        indices = torch.randint(
            len(labels),
            (batch_size,),
            generator=sample_generator
        )

        batch_images = augment_batch(
            images[indices],
            augmentation_generator,
            strong=False
        )

        batch_images = batch_images.to(DEVICE)
        batch_labels = labels[indices].to(DEVICE)

        optimizer.zero_grad()

        logits = model(batch_images)

        loss = criterion(logits, batch_labels)

        loss.backward()
        optimizer.step()
        scheduler.step()

        running_loss += loss.item()
        interval_count += 1

        if update % 100 == 0 or update == updates:

            average_loss = running_loss / interval_count

            record = {
                "update": update,
                "train_loss": average_loss,
                "learning_rate": optimizer.param_groups[0]["lr"]
            }

            if validation_images is not None:

                val_loss, val_accuracy = evaluate(
                    model,
                    validation_images,
                    validation_labels
                )

                record["validation_loss"] = val_loss
                record["validation_accuracy"] = val_accuracy

                print(
                    f"Update {update}/{updates} | "
                    f"Train loss: {average_loss:.4f} | "
                    f"Val loss: {val_loss:.4f} | "
                    f"Val accuracy: {val_accuracy * 100:.2f}%"
                )

            else:

                print(
                    f"Update {update}/{updates} | "
                    f"Train loss: {average_loss:.4f}"
                )

            history.append(record)

            running_loss = 0.0
            interval_count = 0

    synchronize()
    elapsed = time.perf_counter() - start_time

    print(f"Training time: {elapsed:.2f} seconds")

    return model, history, elapsed

def train_student(
    real_images,
    real_labels,
    pseudo_images,
    pseudo_labels,
    seed,
    updates=500,
    batch_size=64,
    learning_rate=0.001,
    pseudo_weight=0.5,
    strong_augmentation=True,
    initial_model=None,
    validation_images=None,
    validation_labels=None
):
    """
    Train a student using real labels and pseudo-labels.

    initial_model=None:
        The student starts from random initialization.

    initial_model=teacher:
        The student starts from the teacher's weights.

    In both cases, the optimizer is initialized afresh.
    """

    if len(pseudo_labels) == 0:
        raise ValueError("No pseudo-labelled examples available.")

    set_seed(seed)

    model = TeachingCNN()

    # Optional warm-start initialization
    if initial_model is not None:
        model.load_state_dict(initial_model.state_dict())

    model = model.to(DEVICE)

    # Same optimizer and schedule as supervised training
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=updates,
        eta_min=0.00001
    )

    criterion = nn.CrossEntropyLoss()

    real_generator = torch.Generator().manual_seed(seed + 1)
    pseudo_generator = torch.Generator().manual_seed(seed + 2)

    real_aug_generator = torch.Generator().manual_seed(seed + 3)
    pseudo_aug_generator = torch.Generator().manual_seed(seed + 4)

    # Maintain equal real and pseudo-labelled batch sizes
    real_count = batch_size // 2
    pseudo_count = batch_size - real_count

    history = []
    running_loss = 0.0
    running_real_loss = 0.0
    running_pseudo_loss = 0.0
    interval_count = 0

    synchronize()
    start_time = time.perf_counter()

    for update in range(1, updates + 1):

        model.train()

        # Sample real labelled examples
        real_indices = torch.randint(
            len(real_labels),
            (real_count,),
            generator=real_generator
        )

        # Sample pseudo-labelled examples
        pseudo_indices = torch.randint(
            len(pseudo_labels),
            (pseudo_count,),
            generator=pseudo_generator
        )

        # Apply weaker augmentation to real labelled images
        real_batch = augment_batch(
            real_images[real_indices],
            real_aug_generator,
            strong=False
        )

        # Apply the chosen augmentation to pseudo-labelled images
        pseudo_batch = augment_batch(
            pseudo_images[pseudo_indices],
            pseudo_aug_generator,
            strong=strong_augmentation
        )

        batch_images = torch.cat([
            real_batch,
            pseudo_batch
        ], dim=0).to(DEVICE)

        optimizer.zero_grad()

        logits = model(batch_images)

        real_logits = logits[:real_count]
        pseudo_logits = logits[real_count:]

        real_loss = criterion(
            real_logits,
            real_labels[real_indices].to(DEVICE)
        )

        pseudo_loss = criterion(
            pseudo_logits,
            pseudo_labels[pseudo_indices].to(DEVICE)
        )

        # Reduce the influence of potentially incorrect pseudo-labels.
        # Normalize the combined loss by the total weight.
        loss = (
            real_loss + pseudo_weight * pseudo_loss
        ) / (1 + pseudo_weight)

        loss.backward()

        optimizer.step()
        scheduler.step()

        running_loss += loss.item()
        running_real_loss += real_loss.item()
        running_pseudo_loss += pseudo_loss.item()

        interval_count += 1

        if update % 100 == 0 or update == updates:

            record = {
                "update": update,
                "train_loss": running_loss / interval_count,
                "real_loss": running_real_loss / interval_count,
                "pseudo_loss": running_pseudo_loss / interval_count,
                "learning_rate": optimizer.param_groups[0]["lr"]
            }

            if validation_images is not None:

                val_loss, val_accuracy = evaluate(
                    model,
                    validation_images,
                    validation_labels
                )

                record["validation_loss"] = val_loss
                record["validation_accuracy"] = val_accuracy

                print(
                    f"Update {update}/{updates} | "
                    f"Loss: {record['train_loss']:.4f} | "
                    f"Val loss: {val_loss:.4f} | "
                    f"Val accuracy: {val_accuracy * 100:.2f}%"
                )

            else:

                print(
                    f"Update {update}/{updates} | "
                    f"Loss: {record['train_loss']:.4f} | "
                    f"Real loss: {record['real_loss']:.4f} | "
                    f"Pseudo loss: {record['pseudo_loss']:.4f}"
                )

            history.append(record)

            running_loss = 0.0
            running_real_loss = 0.0
            running_pseudo_loss = 0.0
            interval_count = 0

    synchronize()
    elapsed = time.perf_counter() - start_time

    print(f"Student training time: {elapsed:.2f} seconds")

    return model, history, elapsed

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-save", action="store_true")

    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    seed = PILOT_SEED

    data = acquire_labels(seed, pilot=True)

    print("Starting supervised pilot")
    print("Seed:", seed)
    print("Training images:", len(data["train_labels"]))
    print("Development images:", len(data["validation_labels"]))
    print("Updates:", args.updates)
    print("Batch size:", args.batch_size)

    model, history, elapsed = train_supervised(

        images=data["train_images"],
        labels=data["train_labels"],

        seed=seed,
        updates=args.updates,
        batch_size=args.batch_size,

        validation_images=data["validation_images"],
        validation_labels=data["validation_labels"]
    )

    if not args.no_save:

        RESULTS_DIR.mkdir(exist_ok=True)
        CHECKPOINT_DIR.mkdir(exist_ok=True)

        run_name = (
            f"pilot_seed_{seed}_steps_{args.updates}"
        )

        torch.save(
            cpu_state_dict(model),
            CHECKPOINT_DIR / f"{run_name}.pt"
        )

        results = {
            "seed": seed,
            "updates": args.updates,
            "batch_size": args.batch_size,
            "training_seconds": elapsed,
            "history": history
        }

        with open(
            RESULTS_DIR / f"{run_name}.json",
            "w"
        ) as file:

            json.dump(results, file, indent=2)

        print("Results and checkpoint saved.")


if __name__ == "__main__":

    main()