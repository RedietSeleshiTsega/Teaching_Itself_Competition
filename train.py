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


ROOT = Path(__file__).resolve().parent

RESULTS_DIR = ROOT / "results"
CHECKPOINT_DIR = ROOT / "checkpoints"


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

    logits = model(prepare_images(images))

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
    validation_labels=None
):

    set_seed(seed)

    model = TeachingCNN()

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

        batch_labels = labels[indices]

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

    elapsed = time.perf_counter() - start_time

    print(f"Training time: {elapsed:.2f} seconds")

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
            model.state_dict(),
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