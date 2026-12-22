import argparse
import json
from pathlib import Path

import torch

from data import acquire_labels, read_idx, PILOT_SEED
from model import TeachingCNN
from filters import select_pseudo_labels

from train import (
    train_student,
    train_supervised,
    prepare_images,
    augment_batch,
    evaluate
)


ROOT = Path(__file__).resolve().parent

RESULTS_DIR = ROOT / "results"
CHECKPOINT_DIR = ROOT / "checkpoints"

UPDATES = 500
BATCH_SIZE = 64

PILOT_COUNT = 5000
STUDENT_SEED = PILOT_SEED + 1

FINAL_SEEDS = [101, 137, 173]


@torch.inference_mode()
def predict_probabilities(
    model,
    images,
    batch_size=256,
    transformed=False,
    seed=0
):
    """
    Generate predictions without accessing true labels.

    Transformed predictions will also be reused by
    the augmentation-agreement verifier.
    """

    model.eval()

    probabilities = []

    generator = torch.Generator().manual_seed(seed)

    for start in range(0, len(images), batch_size):

        batch = images[start:start + batch_size]

        if transformed:

            batch = augment_batch(
                batch,
                generator,
                strong=False
            )

        else:

            batch = prepare_images(batch)

        logits = model(batch)

        probabilities.append(
            torch.softmax(logits, dim=1).cpu()
        )

    return torch.cat(probabilities, dim=0)


def run_training_pilot(smoke=False):

    # Pilot only: 80 fitting labels and 20 development labels
    data = acquire_labels(PILOT_SEED, pilot=True)

    real_images = data["train_images"]
    real_labels = data["train_labels"]

    validation_images = data["validation_images"]
    validation_labels = data["validation_labels"]

    pool_ids = data["pool_ids"]

    # Only load images from the unlabelled pool
    all_images = read_idx("train-images-idx3-ubyte")

    if smoke:

        pool_ids = pool_ids[:512]
        updates = 20
        acceptance_count = 100

    else:

        updates = UPDATES
        acceptance_count = PILOT_COUNT

    pool_images = all_images[pool_ids]

    # Reuse the teacher from the completed supervised pilot
    teacher = TeachingCNN()

    checkpoint = (
        CHECKPOINT_DIR /
        f"pilot_seed_{PILOT_SEED}_steps_500.pt"
    )

    teacher.load_state_dict(
        torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )
    )

    teacher_loss, teacher_accuracy = evaluate(
        teacher,
        validation_images,
        validation_labels
    )

    print(
        f"Teacher validation accuracy: "
        f"{teacher_accuracy * 100:.2f}%"
    )

    # GENERATE
    probabilities = predict_probabilities(
        teacher,
        pool_images
    )

    # VERIFY
    selection = select_pseudo_labels(
        probabilities=probabilities,
        method="confidence",
        count=acceptance_count,
        class_cap=False,
        seed=PILOT_SEED
    )

    # COMMIT
    pseudo_images = pool_images[selection["indices"]]
    pseudo_labels = selection["pseudo_labels"]

    print("Accepted pseudo-labels:", len(pseudo_labels))
    print("Class distribution:", selection["class_counts"].tolist())

    configurations = [
        {
            "name": "fresh_strong_weighted",
            "warm_start": False,
            "strong": True,
            "weight": 0.5
        },
        {
            "name": "warm_strong_weighted",
            "warm_start": True,
            "strong": True,
            "weight": 0.5
        },
        {
            "name": "fresh_weak_weighted",
            "warm_start": False,
            "strong": False,
            "weight": 0.5
        },
        {
            "name": "fresh_strong_equal",
            "warm_start": False,
            "strong": True,
            "weight": 1.0
        }
    ]

    records = []

    # DISTILL — change one training factor at a time
    for configuration in configurations:

        print("\n" + "=" * 50)
        print(configuration["name"])
        print("=" * 50)

        student, history, elapsed = train_student(
            real_images=real_images,
            real_labels=real_labels,
            pseudo_images=pseudo_images,
            pseudo_labels=pseudo_labels,
            seed=STUDENT_SEED,
            updates=updates,
            batch_size=BATCH_SIZE,
            pseudo_weight=configuration["weight"],
            strong_augmentation=configuration["strong"],
            initial_model=(
                teacher if configuration["warm_start"] else None
            ),
            validation_images=validation_images,
            validation_labels=validation_labels
        )

        val_loss, val_accuracy = evaluate(
            student,
            validation_images,
            validation_labels
        )

        records.append({
            **configuration,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
            "training_seconds": elapsed,
            "history": history
        })

    # Compute-matched supervised-only restart
    print("\n" + "=" * 50)
    print("supervised_restart")
    print("=" * 50)

    supervised, history, elapsed = train_supervised(
        images=real_images,
        labels=real_labels,
        seed=STUDENT_SEED,
        updates=updates,
        batch_size=BATCH_SIZE,
        validation_images=validation_images,
        validation_labels=validation_labels
    )

    val_loss, val_accuracy = evaluate(
        supervised,
        validation_images,
        validation_labels
    )

    records.append({
        "name": "supervised_restart",
        "validation_loss": val_loss,
        "validation_accuracy": val_accuracy,
        "training_seconds": elapsed,
        "history": history
    })

    print("\nFINAL TRAINING PILOT COMPARISON")

    for record in records:

        print(
            f"{record['name']:25s} | "
            f"Val accuracy: "
            f"{record['validation_accuracy'] * 100:.2f}% | "
            f"Val loss: {record['validation_loss']:.4f}"
        )

    if not smoke:

        RESULTS_DIR.mkdir(exist_ok=True)

        results = {
            "pilot_seed": PILOT_SEED,
            "student_seed": STUDENT_SEED,
            "updates": updates,
            "accepted_count": len(pseudo_labels),
            "teacher_validation_accuracy": teacher_accuracy,
            "teacher_validation_loss": teacher_loss,
            "accepted_class_counts": (
                selection["class_counts"].tolist()
            ),
            "configurations": records
        }

        output = RESULTS_DIR / "student_training_pilot.json"

        with open(output, "w") as file:

            json.dump(results, file, indent=2)

        print("\nPilot results saved.")

    else:

        print("\nSmoke test completed. No results saved.")

def run_round_zero():
    """
    Establish shared Round 0 teachers for the final study.

    Only acquired training labels and unlabelled images
    are accessible during this stage.
    """

    all_images = read_idx("train-images-idx3-ubyte")

    for seed in FINAL_SEEDS:

        print("\n" + "=" * 60)
        print(f"ROUND 0 — SEED {seed}")
        print("=" * 60)

        checkpoint_dir = (
            CHECKPOINT_DIR / "final" / f"seed_{seed}"
        )

        result_dir = (
            RESULTS_DIR / "final" / f"seed_{seed}"
        )

        checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        result_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        checkpoint_path = checkpoint_dir / "round_0.pt"
        result_path = result_dir / "round_0.json"

        # All 100 acquired labels are used for fitting.
        data = acquire_labels(seed, pilot=False)

        real_images = data["train_images"]
        real_labels = data["train_labels"]

        pool_ids = data["pool_ids"]

        assert len(real_labels) == 100
        assert len(pool_ids) == 59900

        # Reuse a completed Round 0 if the script is restarted.
        if checkpoint_path.exists():

            saved = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True
            )

            assert saved["metadata"]["seed"] == seed
            assert saved["metadata"]["updates"] == UPDATES

            assert torch.equal(
                saved["pool_ids"],
                pool_ids
            )

            with open(result_path, "w") as file:
                json.dump(
                    saved["metadata"],
                    file,
                    indent=2
                )

            print("Completed checkpoint found. Skipping.")
            continue

        # TRAIN THE INITIAL TEACHER
        teacher, history, elapsed = train_supervised(
            images=real_images,
            labels=real_labels,
            seed=seed,
            updates=UPDATES,
            batch_size=BATCH_SIZE
        )

        # GENERATE predictions using unlabelled images only.
        pool_images = all_images[pool_ids]

        probabilities = predict_probabilities(
            teacher,
            pool_images
        )

        confidence, predictions = probabilities.max(dim=1)

        # These measurements do not require true pool labels.
        predicted_class_counts = torch.bincount(
            predictions,
            minlength=10
        )

        metadata = {
            "seed": seed,
            "round": 0,
            "labelled_count": len(real_labels),
            "pool_count": len(pool_ids),
            "updates": UPDATES,
            "batch_size": BATCH_SIZE,
            "training_seconds": elapsed,
            "mean_confidence": confidence.mean().item(),
            "predicted_class_counts": (
                predicted_class_counts.tolist()
            ),
            "history": history
        }

        artifact = {
            "state_dict": teacher.state_dict(),
            "pool_ids": pool_ids,
            "probabilities": probabilities,
            "metadata": metadata
        }

        # Write to a temporary file first to avoid leaving
        # incomplete checkpoints if training is interrupted.
        temporary_path = (
            checkpoint_dir / "round_0.tmp"
        )

        torch.save(artifact, temporary_path)

        temporary_path.replace(checkpoint_path)

        with open(result_path, "w") as file:

            json.dump(metadata, file, indent=2)

        print(
            "Mean prediction confidence:",
            round(metadata["mean_confidence"], 4)
        )

        print(
            "Predicted class distribution:",
            metadata["predicted_class_counts"]
        )

        print(f"Round 0 saved for seed {seed}.")

    print("\nAll three Round 0 teachers are ready.")

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--round-zero", action="store_true")

    parser.add_argument("--threads", type=int, default=4)

    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)


    if args.round_zero:
        run_round_zero()
        
    else:
        run_training_pilot(smoke=args.smoke)

    