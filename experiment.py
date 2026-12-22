import argparse
import json
from pathlib import Path

import torch

from data import acquire_labels, read_idx, PILOT_SEED
from model import TeachingCNN
from filters import select_pseudo_labels
from runtime import (
    DEVICE, RUN_ROOT, cpu_state_dict, runtime_info
)

from train import (
    train_student,
    train_supervised,
    prepare_images,
    augment_batch,
    evaluate
)


ROOT = Path(__file__).resolve().parent

RESULTS_DIR = RUN_ROOT / "results"
CHECKPOINT_DIR = RUN_ROOT / "checkpoints"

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

        logits = model(batch.to(DEVICE))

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
    teacher = TeachingCNN().to(DEVICE)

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
            "state_dict": cpu_state_dict(teacher),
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

# ---------------------------------------------------------------------
# Final competition experiment. This section never evaluates hidden labels.
# ---------------------------------------------------------------------

# Round 1 compares every verifier with identical pseudo-label counts.
SCREEN_BRANCHES = [
    "augmentation_cap", "confidence", "confidence_cap", "random",
    "random_cap", "margin", "margin_cap", "entropy", "entropy_cap",
    "augmentation", "ensemble", "ensemble_cap", "supervised_only"
]

# These branches are specified before measuring any test or pool accuracy.
# Reuse their Round 1 checkpoints from the comprehensive comparison.
MAIN_BRANCHES = [
    "augmentation_cap", "confidence", "confidence_cap",
    "random", "supervised_only"
]

THRESHOLDS = {
    "threshold_000": 0.00,
    "threshold_080": 0.80,
    "threshold_095": 0.95
}

MAX_ROUNDS = 8
THRESHOLD_ROUNDS = 3
STABILITY_THRESHOLD = 0.02
STABILITY_PATIENCE = 2
PSEUDO_WEIGHT = 0.5
CAP_FACTOR = 1.25


def final_config():
    """Every final branch follows the same prespecified training settings."""
    return {
        "runtime": runtime_info(),
        "seeds": FINAL_SEEDS,
        "updates": UPDATES,
        "batch_size": BATCH_SIZE,
        "pseudo_weight": PSEUDO_WEIGHT,
        "cap_factor": CAP_FACTOR,
        "acceptance_schedule": [5000 * r for r in range(1, MAX_ROUNDS + 1)],
        "screen_branches": SCREEN_BRANCHES,
        "main_branches": MAIN_BRANCHES,
        "primary_branch": "augmentation_cap",
        "thresholds": THRESHOLDS,
        "threshold_rounds": THRESHOLD_ROUNDS,
        "max_rounds": MAX_ROUNDS,
        "stability_threshold": STABILITY_THRESHOLD,
        "stability_patience": STABILITY_PATIENCE,
        "warm_start": True,
        "strong_pseudo_augmentation": True,
        "verification_views": 2,
        "auxiliary_seed_offsets": [100000, 200000]
    }


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def save_artifact(path, artifact):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(artifact, temp)
    temp.replace(path)


def load_artifact(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_teacher(artifact):
    model = TeachingCNN().to(DEVICE)
    model.load_state_dict(artifact["state_dict"])
    return model


def final_paths(seed, branch, round_number):
    relative = Path(f"seed_{seed}")
    if branch is not None:
        relative /= branch
    return (
        CHECKPOINT_DIR / "final" / relative / f"round_{round_number}.pt",
        RESULTS_DIR / "final" / relative / f"round_{round_number}.json"
    )


def register_plan():
    """Reject accidental changes to experimental settings on a resumed run."""
    path = RESULTS_DIR / "final" / "plan.json"
    plan = final_config()
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != plan:
            raise RuntimeError(
                "Final experiment configuration changed. Preserve the old run "
                "and use a separate results directory before changing settings."
            )
    else:
        write_json(path, plan)


def ensure_unfrozen():
    """Never extend the final training run after its evaluation boundary."""
    if (RESULTS_DIR / "final" / "frozen.json").exists():
        raise RuntimeError(
            "The final training artifacts are frozen. Do not modify them "
            "after hidden-label evaluation."
        )


def get_final_data(seed, all_images):
    data = acquire_labels(seed, pilot=False)
    assert len(data["train_labels"]) == 100
    assert len(data["pool_ids"]) == 59900
    assert len(data["validation_labels"]) == 0
    assert torch.bincount(data["train_labels"], minlength=10).tolist() == [10] * 10
    return data, all_images[data["pool_ids"]]


def load_round_zero(seed, data):
    path, result_path = final_paths(seed, None, 0)
    if not path.exists():
        raise FileNotFoundError(f"Missing Round 0: {path}; run --round-zero first.")
    artifact = load_artifact(path)
    meta = artifact["metadata"]
    assert meta["seed"] == seed and meta["round"] == 0
    assert meta["updates"] == UPDATES and meta["batch_size"] == BATCH_SIZE
    assert torch.equal(artifact["pool_ids"], data["pool_ids"])
    assert artifact["probabilities"].shape == (59900, 10)
    assert torch.isfinite(artifact["probabilities"]).all()
    return artifact


def verification_context(seed, round_number, teacher, pool_images,
                         pool_ids, use_ensemble=False, data=None, smoke=False):
    """
    Two deterministic weakly transformed views.
    For the Round 1 ensemble, train two independent supervised teachers
    on the identical acquired labels. They verify, not replace, primary labels.
    """
    import time
    tag = "screen" if use_ensemble else "augmentation_cap"
    path = (CHECKPOINT_DIR / "final" / f"seed_{seed}" /
            "verification" / tag / f"round_{round_number}.pt")

    if not smoke and path.exists():
        cached = load_artifact(path)
        assert torch.equal(cached["pool_ids"], pool_ids)
        assert cached["seed"] == seed and cached["round"] == round_number
        return cached

    started = time.perf_counter()
    view_probs = torch.stack([
        predict_probabilities(
            teacher, pool_images, transformed=True,
            seed=seed + 10000 * round_number + 1
        ),
        predict_probabilities(
            teacher, pool_images, transformed=True,
            seed=seed + 10000 * round_number + 2
        )
    ])
    view_seconds = time.perf_counter() - started

    ensemble_probs = None
    auxiliary_seconds = 0.0
    auxiliary_inference_seconds = 0.0
    auxiliary_states = []

    if use_ensemble:
        if data is None:
            raise ValueError("Acquired labels required for ensemble.")
        predictions = []
        for offset in (100000, 200000):
            print(f"Training independent ensemble teacher: {seed + offset}", flush=True)
            model, _, elapsed = train_supervised(
                images=data["train_images"], labels=data["train_labels"],
                seed=seed + offset, updates=20 if smoke else UPDATES,
                batch_size=BATCH_SIZE
            )
            auxiliary_seconds += elapsed
            started = time.perf_counter()
            predictions.append(predict_probabilities(model, pool_images))
            auxiliary_inference_seconds += time.perf_counter() - started
            auxiliary_states.append(cpu_state_dict(model))
        ensemble_probs = torch.stack(predictions)

    artifact = {
        "seed": seed, "round": round_number, "pool_ids": pool_ids,
        "view_probabilities": view_probs,
        "ensemble_probabilities": ensemble_probs,
        "auxiliary_states": auxiliary_states,
        "view_seconds": view_seconds,
        "auxiliary_training_seconds": auxiliary_seconds,
        "auxiliary_inference_seconds": auxiliary_inference_seconds
    }
    if not smoke:
        save_artifact(path, artifact)
    return artifact


def select_for_branch(branch, probabilities, seed, round_number, context=None,
                      smoke=False):
    """Apply only teacher predictions; the withheld labels are not passed in."""
    if branch == "supervised_only":
        return {
            "indices": torch.empty(0, dtype=torch.long),
            "pseudo_labels": torch.empty(0, dtype=torch.long),
            "class_counts": torch.zeros(10, dtype=torch.long),
            "accepted_count": 0, "requested_cap": None, "effective_cap": None
        }

    if branch in THRESHOLDS:
        confidence, labels = probabilities.max(dim=1)
        indices = torch.where(confidence >= THRESHOLDS[branch])[0]
        return {
            "indices": indices,
            "pseudo_labels": labels[indices],
            "class_counts": torch.bincount(labels[indices], minlength=10),
            "accepted_count": len(indices),
            "requested_cap": None, "effective_cap": None
        }

    cap = branch.endswith("_cap")
    method = branch[:-4] if cap else branch
    count = min(100 if smoke else 5000 * round_number, len(probabilities))

    return select_pseudo_labels(
        probabilities=probabilities,
        method=method,
        count=count,
        seed=seed + 20000 * round_number,
        class_cap=cap,
        cap_factor=CAP_FACTOR,
        view_probabilities=(
            context["view_probabilities"] if method == "augmentation" else None
        ),
        ensemble_probabilities=(
            context["ensemble_probabilities"] if method == "ensemble" else None
        )
    )


def train_branch_round(seed, branch, round_number, parent, data, pool_images,
                       context=None, smoke=False):
    """
    GENERATE: use saved predictions from the preceding model.
    VERIFY: apply a prespecified filter.
    COMMIT: save selected IDs and the teacher's own hard labels.
    DISTILL: warm-start a fresh optimizer and train on real + pseudo data.
    """
    import time
    path, result_path = final_paths(seed, branch, round_number)
    pool_ids = data["pool_ids"]
    probabilities = parent["probabilities"]
    assert torch.equal(parent["pool_ids"], pool_ids)
    updates = 20 if smoke else UPDATES
    fit_seed = seed + 1000 * round_number

    # Verify completed checkpoints before skipping them on restart.
    if not smoke and path.exists():
        saved = load_artifact(path)
        meta = saved["metadata"]
        assert meta["seed"] == seed and meta["branch"] == branch
        assert meta["round"] == round_number and meta["fit_seed"] == fit_seed
        assert torch.equal(saved["pool_ids"], pool_ids)
        assert torch.equal(
            saved["committed_labels"],
            probabilities.argmax(dim=1)[saved["selected_positions"]]
        )
        write_json(result_path, meta)
        print(f"Seed {seed} / {branch} / R{round_number}: already completed", flush=True)
        return saved

    parent_model = load_teacher(parent)
    selection_started = time.perf_counter()
    selection = select_for_branch(
        branch, probabilities, seed, round_number, context=context, smoke=smoke
    )
    selection_seconds = time.perf_counter() - selection_started

    positions = selection["indices"].long()
    pseudo_labels = selection["pseudo_labels"].long()
    n = len(positions)
    assert n == selection.get("accepted_count", n)
    assert len(positions.unique()) == n
    assert torch.equal(pseudo_labels, probabilities.argmax(dim=1)[positions])
    assert int(selection["class_counts"].sum()) == n
    if branch != "supervised_only" and branch not in THRESHOLDS:
        assert n == min(100 if smoke else 5000 * round_number, len(pool_ids))

    # Commit the exact teacher-generated targets before training.
    selection_path = path.with_name(f"round_{round_number}_selection.pt")
    if not smoke:
        if selection_path.exists():
            committed = load_artifact(selection_path)
            assert torch.equal(committed["positions"], positions)
            assert torch.equal(committed["labels"], pseudo_labels)
        else:
            save_artifact(selection_path, {
                "positions": positions, "ids": pool_ids[positions],
                "labels": pseudo_labels
            })

    print(f"\nSeed {seed} | {branch} | R{round_number} | accepted {n}", flush=True)

    if branch == "supervised_only":
        # Same optimizer-update budget and warm start, but all real samples.
        model, history, elapsed = train_supervised(
            images=data["train_images"], labels=data["train_labels"],
            seed=fit_seed, updates=updates, batch_size=BATCH_SIZE,
            initial_model=parent_model
        )
        fit_updates = updates

    elif n == 0:
        # An empty threshold selection adds no training data, so retain teacher.
        # Record zero updates and undefined pseudo-label accuracy in evaluation.
        model, history, elapsed, fit_updates = parent_model, [], 0.0, 0

    else:
        model, history, elapsed = train_student(
            real_images=data["train_images"], real_labels=data["train_labels"],
            pseudo_images=pool_images[positions], pseudo_labels=pseudo_labels,
            seed=fit_seed, updates=updates, batch_size=BATCH_SIZE,
            pseudo_weight=PSEUDO_WEIGHT, strong_augmentation=True,
            initial_model=parent_model
        )
        fit_updates = updates

    started = time.perf_counter()
    student_probabilities = (
        predict_probabilities(model, pool_images) if fit_updates
        else probabilities
    )
    inference_seconds = time.perf_counter() - started
    old_predictions = probabilities.argmax(dim=1)
    confidence, student_predictions = student_probabilities.max(dim=1)

    # Visible stopping signal: changes over the very same complete pool.
    change_rate = (student_predictions != old_predictions).float().mean().item()

    meta = {
        "seed": seed, "branch": branch, "round": round_number,
        "fit_seed": fit_seed, "updates": fit_updates, "batch_size": BATCH_SIZE,
        "labelled_count": len(data["train_labels"]), "pool_count": len(pool_ids),
        "accepted_count": n, "acceptance_fraction": n / len(pool_ids),
        "accepted_class_counts": selection["class_counts"].tolist(),
        "requested_cap": selection.get("requested_cap"),
        "effective_cap": selection.get("effective_cap"),
        "teacher_accepted_mean_confidence": (
            probabilities.max(dim=1).values[positions].mean().item() if n else None
        ),
        "student_mean_confidence": confidence.mean().item(),
        "student_class_counts": torch.bincount(
            student_predictions, minlength=10
        ).tolist(),
        "prediction_change_rate": change_rate,
        "selection_seconds": selection_seconds,
        "training_seconds": elapsed,
        "inference_seconds": inference_seconds,
        "verification_view_seconds": (
            context["view_seconds"] if branch.startswith("augmentation") else 0.0
        ),
        "ensemble_extra_training_seconds": (
            context["auxiliary_training_seconds"] if branch.startswith("ensemble") else 0.0
        ),
        "ensemble_extra_inference_seconds": (
            context["auxiliary_inference_seconds"] if branch.startswith("ensemble") else 0.0
        ),
        "history": history
    }

    artifact = {
        "state_dict": cpu_state_dict(model), "pool_ids": pool_ids,
        "probabilities": student_probabilities,
        "selected_positions": positions, "committed_ids": pool_ids[positions],
        "committed_labels": pseudo_labels,
        "metadata": meta
    }

    if not smoke:
        save_artifact(path, artifact)
        write_json(result_path, meta)

    print(f"Prediction change rate: {change_rate * 100:.2f}%", flush=True)
    return artifact


def run_screen(seeds=None, smoke=False):
    """A one-round, 12-filter comparison plus supervised control."""
    if not smoke:
        ensure_unfrozen()
        register_plan()
    all_images = read_idx("train-images-idx3-ubyte")
    # Smoke test uses one seed and a small subset; it writes NO final artifacts.
    seeds = [FINAL_SEEDS[0]] if smoke else (seeds or FINAL_SEEDS)
    for seed in seeds:
        data, pool_images = get_final_data(seed, all_images)
        root = load_round_zero(seed, data)

        if smoke:
            data = dict(data)
            data["pool_ids"] = data["pool_ids"][:512]
            pool_images = pool_images[:512]
            root = dict(root)
            root["pool_ids"] = root["pool_ids"][:512]
            root["probabilities"] = root["probabilities"][:512]

        context = verification_context(
            seed, 1, load_teacher(root), pool_images, data["pool_ids"],
            use_ensemble=True, data=data, smoke=smoke
        )
        # Four methods exercise all live inference paths and supervised training.
        branches = (["confidence_cap", "augmentation_cap", "ensemble_cap",
                     "supervised_only"] if smoke else SCREEN_BRANCHES)
        for branch in branches:
            train_branch_round(
                seed, branch, 1, root, data, pool_images, context, smoke=smoke
            )

        print(f"Seed {seed}: filter screen complete.", flush=True)

    if smoke:
        print("Screen smoke passed; no final artifacts saved.", flush=True)
    else:
        print("Round 1 screen complete for requested seeds.", flush=True)


def load_completed_round(seed, branch, round_number):
    path, _ = final_paths(seed, branch, round_number)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run --screen first.")
    return load_artifact(path)


def run_main(seeds=None):
    """
    The proposed augmentation-cap branch determines each seed's actual stopping
    horizon. Other predeclared branches receive exactly that many rounds.
    """
    ensure_unfrozen()
    register_plan()
    all_images = read_idx("train-images-idx3-ubyte")
    primary = MAIN_BRANCHES[0]

    for seed in (seeds or FINAL_SEEDS):
        data, pool_images = get_final_data(seed, all_images)
        root = load_round_zero(seed, data)
        primary_artifact = load_completed_round(seed, primary, 1)

        # Reconstruct the stopping decision even when resuming from checkpoints.
        streak = int(primary_artifact["metadata"]["prediction_change_rate"] <
                     STABILITY_THRESHOLD)
        round_number = 1
        reason = "max_rounds"

        while round_number < MAX_ROUNDS and streak < STABILITY_PATIENCE:
            round_number += 1
            context = verification_context(
                seed, round_number, load_teacher(primary_artifact),
                pool_images, data["pool_ids"]
            )
            primary_artifact = train_branch_round(
                seed, primary, round_number, primary_artifact,
                data, pool_images, context=context
            )
            changed = primary_artifact["metadata"]["prediction_change_rate"]
            streak = streak + 1 if changed < STABILITY_THRESHOLD else 0

        if streak >= STABILITY_PATIENCE:
            reason = "two_consecutive_changes_below_2_percent"

        horizon = round_number
        stop_path = RESULTS_DIR / "final" / f"seed_{seed}" / "main_stop.json"
        stop = {
            "seed": seed, "primary_branch": primary,
            "rounds_executed": horizon, "reason": reason,
            "retained_round": horizon, "stability_streak": streak,
            "max_rounds": MAX_ROUNDS
        }
        write_json(stop_path, stop)

        # Controls run for the SAME horizon; no test-based model selection.
        # Round 1 already exists from the full filter comparison.
        for branch in MAIN_BRANCHES[1:]:
            previous = load_completed_round(seed, branch, 1)
            for r in range(2, horizon + 1):
                previous = train_branch_round(
                    seed, branch, r, previous, data, pool_images
                )

        print(f"Seed {seed} main study: {horizon} rounds, {reason}", flush=True)


def run_thresholds(seeds=None):
    """Separate one-variable failure experiment; actual counts may differ."""
    ensure_unfrozen()
    register_plan()
    all_images = read_idx("train-images-idx3-ubyte")

    for seed in (seeds or FINAL_SEEDS):
        data, pool_images = get_final_data(seed, all_images)
        root = load_round_zero(seed, data)
        for branch in THRESHOLDS:
            previous = root
            for r in range(1, THRESHOLD_ROUNDS + 1):
                previous = train_branch_round(
                    seed, branch, r, previous, data, pool_images
                )
        print(f"Seed {seed}: threshold study complete.", flush=True)


def freeze_final():
    """Verify complete coverage and hash training artifacts BEFORE evaluation."""
    import hashlib

    ensure_unfrozen()
    register_plan()
    base = RESULTS_DIR / "final"

    checked = []
    for seed in FINAL_SEEDS:
        path, result_path = final_paths(seed, None, 0)
        assert path.exists() and result_path.exists(), (seed, "round_zero")
        for branch in SCREEN_BRANCHES:
            path, result_path = final_paths(seed, branch, 1)
            assert path.exists() and result_path.exists(), (seed, branch, 1)
        stop = json.loads((base / f"seed_{seed}" / "main_stop.json").read_text())
        horizon = stop["rounds_executed"]
        assert 1 <= horizon <= MAX_ROUNDS
        for branch in MAIN_BRANCHES:
            for r in range(1, horizon + 1):
                path, result_path = final_paths(seed, branch, r)
                assert path.exists() and result_path.exists(), (seed, branch, r)
        for branch in THRESHOLDS:
            for r in range(1, THRESHOLD_ROUNDS + 1):
                path, result_path = final_paths(seed, branch, r)
                assert path.exists() and result_path.exists(), (seed, branch, r)
        checked.append({"seed": seed, "main_rounds": horizon,
                        "stop_reason": stop["reason"]})

    sources = [ROOT / x for x in (
        "data.py", "model.py", "train.py", "filters.py", "experiment.py", "runtime.py", "PROTOCOL.md"
    )]
    paths = sources + list((CHECKPOINT_DIR / "final").rglob("*.pt")) + [
        p for p in base.rglob("*.json") if p.name != "frozen.json"
    ]
    hashes = {
        (
            "source/" + p.relative_to(ROOT).as_posix()
            if p in sources
            else p.relative_to(RUN_ROOT).as_posix()
        ): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(paths)
    }
    write_json(base / "frozen.json", {
        "config": final_config(), "completed_seeds": checked,
        "torch_version": str(torch.__version__), "sha256": hashes
    })
    print(f"Training frozen: {len(hashes)} source/artifact hashes.", flush=True)
    print("Hidden-label evaluation may now be implemented separately.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--round-zero", action="store_true")
    mode.add_argument("--screen-smoke", action="store_true")
    mode.add_argument("--screen", action="store_true")
    mode.add_argument("--main", action="store_true")
    mode.add_argument("--thresholds", action="store_true")
    mode.add_argument("--all-final", action="store_true")
    mode.add_argument("--freeze", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, choices=FINAL_SEEDS)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    seeds = [args.seed] if args.seed is not None else None

    if args.round_zero:
        ensure_unfrozen()
        register_plan()
        run_round_zero()
    elif args.screen_smoke:
        run_screen(smoke=True)
    elif args.screen:
        run_screen(seeds=seeds)
    elif args.main:
        run_main(seeds=seeds)
    elif args.thresholds:
        run_thresholds(seeds=seeds)
    elif args.all_final:
        if seeds is not None:
            parser.error("--all-final requires all three seeds; omit --seed")
        ensure_unfrozen()
        register_plan()
        run_round_zero()
        run_screen()
        run_main()
        run_thresholds()
        freeze_final()
    elif args.freeze:
        if seeds is not None:
            parser.error("--freeze requires all three seeds; omit --seed")
        freeze_final()
    else:
        run_training_pilot(smoke=args.smoke)
