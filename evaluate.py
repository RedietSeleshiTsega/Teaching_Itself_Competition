
import csv
import json
import hashlib
import statistics

from collections import defaultdict

import torch

from data import read_idx, acquire_labels
from model import TeachingCNN
from experiment import predict_probabilities
from runtime import ROOT, RUN_ROOT, DEVICE, runtime_info


CHECKPOINTS = RUN_ROOT / "checkpoints" / "final"
RESULTS = RUN_ROOT / "results" / "final"
OUTPUT = RUN_ROOT / "evaluation"

CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress",
    "Coat", "Sandal", "Shirt", "Sneaker", "Bag",
    "Ankle boot"
]


# ==========================================
# 1. VERIFY THE TRAINING FREEZE
# ==========================================

def verify_freeze():

    freeze_path = RESULTS / "frozen.json"

    if not freeze_path.exists():
        raise RuntimeError(
            "Training must be frozen before evaluation."
        )

    frozen = json.loads(freeze_path.read_text())

    for relative_path, expected_hash in frozen["sha256"].items():

        if relative_path.startswith("source/"):
            path = ROOT / relative_path.removeprefix("source/")
        else:
            path = RUN_ROOT / relative_path

        if not path.is_file():
            raise FileNotFoundError(path)

        with open(path, "rb") as file:
            actual_hash = hashlib.file_digest(
                file, "sha256"
            ).hexdigest()

        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Frozen artifact changed: {path}"
            )

    print(
        f"Verified {len(frozen['sha256'])} frozen hashes.",
        flush=True
    )

    return frozen


# ==========================================
# 2. EVALUATION HELPERS
# ==========================================

def accuracy(predictions, labels):
    return 100 * (predictions == labels).float().mean().item()


def load_checkpoint(seed, branch=None, round_number=0):

    path = CHECKPOINTS / f"seed_{seed}"

    if branch is not None:
        path = path / branch

    path = path / f"round_{round_number}.pt"

    return torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )


@torch.inference_mode()
def test_predictions(artifact, test_images):

    model = TeachingCNN()
    model.load_state_dict(artifact["state_dict"])

    model = model.to(DEVICE)
    model.eval()

    return predict_probabilities(model, test_images)


def calibration(probabilities, labels, bins=10):
    """
    Expected calibration error in percentage points.

    Compare predicted confidence with empirical correctness
    using fixed-width confidence bins.
    """

    confidence, predictions = probabilities.max(dim=1)

    correct = predictions.eq(labels).float()

    ece = 0.0
    records = []

    for index in range(bins):

        lower = index / bins
        upper = (index + 1) / bins

        mask = confidence.ge(lower)

        if index < bins - 1:
            mask &= confidence.lt(upper)
        else:
            mask &= confidence.le(upper)

        count = int(mask.sum())

        if count == 0:
            continue

        average_confidence = confidence[mask].mean().item()
        empirical_accuracy = correct[mask].mean().item()

        ece += (
            count / len(labels)
        ) * abs(
            average_confidence - empirical_accuracy
        )

        records.append({
            "bin": index,
            "count": count,
            "mean_confidence_pct": average_confidence * 100,
            "accuracy_pct": empirical_accuracy * 100
        })

    return ece * 100, records


def class_accuracy(predictions, labels):

    result = {}

    for class_id in range(10):

        mask = labels == class_id

        result[f"test_class_{class_id}_pct"] = (
            accuracy(predictions[mask], labels[mask])
        )

    return result


# ==========================================
# 3. EVALUATE ONE FROZEN MODEL
# ==========================================

def evaluate_round(
    seed,
    branch,
    round_number,
    parent,
    student,
    pool_labels,
    test_images,
    test_labels,
    baseline_accuracy,
    previous_test_accuracy,
    previous_student=None
):

    parent_probabilities = parent["probabilities"]
    student_probabilities = student["probabilities"]

    assert torch.equal(
        parent["pool_ids"], student["pool_ids"]
    )

    assert len(pool_labels) == len(student_probabilities)

    parent_predictions = parent_probabilities.argmax(dim=1)
    student_predictions = student_probabilities.argmax(dim=1)

    # The generator's correctness across the entire pool.
    generation = accuracy(parent_predictions, pool_labels)

    # Independent test-set predictions.
    test_probs = test_predictions(student, test_images)
    test_pred = test_probs.argmax(dim=1)

    test_acc = accuracy(test_pred, test_labels)

    ece, calibration_bins = calibration(
        student_probabilities,
        pool_labels
    )

    record = {
        "seed": seed,
        "branch": branch,
        "round": round_number,
        "test_accuracy_pct": test_acc,
        "generator_accuracy_pct": generation,
        "student_pool_accuracy_pct": accuracy(
            student_predictions, pool_labels
        ),
        "gain_from_round0_pp": test_acc - baseline_accuracy,
        "gain_from_parent_pp": test_acc - previous_test_accuracy,
        "pool_ece_pp": ece,
        "calibration_bins": calibration_bins,
        "mean_confidence_pct": (
            student_probabilities.max(dim=1).values.mean().item()
            * 100
        ),
        "prediction_change_pct": 100 * (
            student_predictions != parent_predictions
        ).float().mean().item(),
        "accepted_count": 0,
        "acceptance_pct": 0.0,
        "pseudo_label_accuracy_pct": None,
        "verification_gap_pp": None,
        "wrong_accepted_count": 0,
        "class_skew": None,
        "persistent_wrong_count": None,
        "previous_wrong_count": None,
        "wrong_persistence_pct": None,
        "wrong_confidence_increase_pct": None
    }

    record.update(
        class_accuracy(test_pred, test_labels)
    )

    # Round 0 and supervised-only controls have no pseudo-labels.
    if round_number == 0:

        for class_id in range(10):
            record[f"accepted_pred_class_{class_id}"] = 0
            record[f"accepted_true_class_{class_id}"] = 0

        return record

    positions = student["selected_positions"].long()
    committed = student["committed_labels"].long()

    n = len(positions)

    assert n == student["metadata"]["accepted_count"]
    assert len(positions.unique()) == n

    assert torch.equal(
        committed,
        parent_predictions[positions]
    )

    assert torch.equal(
        student["committed_ids"],
        student["pool_ids"][positions]
    )

    record["accepted_count"] = n
    record["acceptance_pct"] = (
        100 * n / len(pool_labels)
    )

    # Measure the actual labels committed before training,
    # rather than re-selecting them after looking at ground truth.
    truth = pool_labels[positions]

    predicted_counts = torch.bincount(
        committed,
        minlength=10
    )

    true_counts = torch.bincount(
        truth,
        minlength=10
    )

    assert predicted_counts.tolist() == (
        student["metadata"]["accepted_class_counts"]
    )

    for class_id in range(10):

        record[f"accepted_pred_class_{class_id}"] = int(
            predicted_counts[class_id]
        )

        record[f"accepted_true_class_{class_id}"] = int(
            true_counts[class_id]
        )

    if n == 0:
        return record

    pseudo_accuracy = accuracy(committed, truth)

    record["pseudo_label_accuracy_pct"] = pseudo_accuracy

    # Positive gap means the selected subset is cleaner
    # than the generator's overall output.
    record["verification_gap_pp"] = (
        pseudo_accuracy - generation
    )

    # Total variation distance from a uniform class distribution.
    record["class_skew"] = 0.5 * (
        predicted_counts.float() / n - 0.1
    ).abs().sum().item()

    wrong = committed != truth

    record["wrong_accepted_count"] = int(wrong.sum())

    # Did the student increase confidence in an incorrect target?
    if wrong.any():

        old_support = parent_probabilities[
            positions[wrong], committed[wrong]
        ]

        new_support = student_probabilities[
            positions[wrong], committed[wrong]
        ]

        record["wrong_confidence_increase_pct"] = (
            100 * (new_support > old_support)
            .float().mean().item()
        )

    # Measure persistence of incorrect committed labels between rounds.
    if previous_student is not None:

        old_positions = previous_student["selected_positions"]
        old_committed = previous_student["committed_labels"]

        old_wrong = (
            old_committed != pool_labels[old_positions]
        )

        previous_wrong_count = int(old_wrong.sum())

        current_labels = torch.full(
            (len(pool_labels),),
            -1,
            dtype=torch.long
        )

        current_labels[positions] = committed

        persistent = (
            current_labels[old_positions[old_wrong]]
            == old_committed[old_wrong]
        )

        persistent_count = int(persistent.sum())

        record["previous_wrong_count"] = previous_wrong_count
        record["persistent_wrong_count"] = persistent_count

        if previous_wrong_count > 0:

            record["wrong_persistence_pct"] = (
                100 * persistent_count / previous_wrong_count
            )

    return record


# ==========================================
# 4. AGGREGATE ACROSS THREE SEEDS
# ==========================================

def aggregate(records):

    grouped = defaultdict(list)

    for row in records:
        grouped[(row["branch"], row["round"])].append(row)

    summary = []

    for (branch, round_number), values in grouped.items():

        assert len(values) == 3
        assert len({v["seed"] for v in values}) == 3

        row = {
            "branch": branch,
            "round": round_number,
            "seeds": 3
        }

        for key in values[0]:

            if key in [
                "seed", "branch", "round",
                "calibration_bins"
            ]:
                continue

            numbers = [
                item[key]
                for item in values
                if isinstance(item.get(key), (int, float))
            ]

            row[f"{key}_n"] = len(numbers)

            # Do not silently average fewer than three seeds.
            if len(numbers) == 3:

                row[f"{key}_mean"] = statistics.mean(numbers)
                row[f"{key}_sd"] = statistics.stdev(numbers)

            else:

                row[f"{key}_mean"] = None
                row[f"{key}_sd"] = None

        summary.append(row)

    return summary


def add_control_comparisons(records):

    lookup = {
        (r["seed"], r["branch"], r["round"]): r
        for r in records
    }

    for row in records:

        key = (row["seed"], "supervised_only", row["round"])
        control = lookup.get(key)

        row["gain_over_supervised_pp"] = (
            row["test_accuracy_pct"]
            - control["test_accuracy_pct"]
            if control is not None
            else None
        )

        key = (row["seed"], "random", row["round"])
        random_control = lookup.get(key)

        row["gain_over_random_pp"] = (
            row["test_accuracy_pct"]
            - random_control["test_accuracy_pct"]
            if (
                random_control is not None
                and row["accepted_count"] > 0
                and row["accepted_count"]
                == random_control["accepted_count"]
            )
            else None
        )


# ==========================================
# 5. SAVE AND DISPLAY RESULTS
# ==========================================

def save_csv(path, rows):

    fields = list(dict.fromkeys(
        key
        for row in rows
        for key in row
    ))

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def display_summary(summary):

    print("\n" + "=" * 80)
    print("FINAL TEST ACCURACY ACROSS THREE SEEDS")
    print("=" * 80)

    for row in summary:

        branch = row["branch"]
        round_number = row["round"]

        if (
            branch == "round0"
            or round_number == 1
            or round_number == 8
            or (
                branch.startswith("threshold")
                and round_number == 3
            )
        ):

            acc = row["test_accuracy_pct_mean"]
            spread = row["test_accuracy_pct_sd"]

            gap = row["verification_gap_pp_mean"]

            gap_text = (
                f"{gap:+.2f} pp"
                if gap is not None
                else "N/A"
            )

            print(
                f"{branch:20s} | "
                f"R{round_number} | "
                f"Test: {acc:.2f} ± {spread:.2f}% | "
                f"Gap: {gap_text}"
            )


# ==========================================
# 6. RUN THE INDEPENDENT EVALUATION
# ==========================================

def main():

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    frozen = verify_freeze()

    config = frozen["config"]

    # Ground truth is accessed only after the freeze is verified.
    all_train_labels = read_idx(
        "train-labels-idx1-ubyte"
    ).long()

    test_images = read_idx("t10k-images-idx3-ubyte")

    test_labels = read_idx(
        "t10k-labels-idx1-ubyte"
    ).long()

    assert len(test_images) == 10000

    records = []

    for seed_info in frozen["completed_seeds"]:

        seed = seed_info["seed"]
        horizon = seed_info["main_rounds"]

        acquired = acquire_labels(seed, pilot=False)
        pool_ids = acquired["pool_ids"]

        pool_labels = all_train_labels[pool_ids]

        assert len(pool_labels) == 59900

        root = load_checkpoint(seed)

        assert torch.equal(root["pool_ids"], pool_ids)

        root_probs = test_predictions(root, test_images)

        baseline_acc = accuracy(
            root_probs.argmax(dim=1), test_labels
        )

        baseline = evaluate_round(
            seed, "round0", 0,
            root, root, pool_labels,
            test_images, test_labels,
            baseline_acc, baseline_acc
        )

        records.append(baseline)

        # Evaluate precisely the trained configurations
        # specified before hidden-label measurement.
        branch_rounds = {
            branch: 1
            for branch in config["screen_branches"]
        }

        for branch in config["main_branches"]:
            branch_rounds[branch] = horizon

        for branch in config["thresholds"]:
            branch_rounds[branch] = config["threshold_rounds"]

        for branch, last_round in branch_rounds.items():

            parent = root
            previous_student = None
            previous_accuracy = baseline_acc

            for round_number in range(1, last_round + 1):

                student = load_checkpoint(
                    seed, branch, round_number
                )

                record = evaluate_round(
                    seed, branch, round_number,
                    parent, student,
                    pool_labels, test_images, test_labels,
                    baseline_acc, previous_accuracy,
                    previous_student
                )

                records.append(record)

                print(
                    f"Seed {seed} | {branch} | "
                    f"R{round_number} | "
                    f"Test {record['test_accuracy_pct']:.2f}%",
                    flush=True
                )

                previous_accuracy = record["test_accuracy_pct"]
                previous_student = student
                parent = student

    add_control_comparisons(records)

    summary = aggregate(records)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    (OUTPUT / "per_seed_results.json").write_text(
        json.dumps(records, indent=2, allow_nan=False)
    )

    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )

    # Calibration details remain available in JSON.
    csv_records = [
        {
            key: value
            for key, value in row.items()
            if key != "calibration_bins"
        }
        for row in records
    ]

    save_csv(
        OUTPUT / "per_seed_results.csv",
        csv_records
    )

    save_csv(
        OUTPUT / "summary.csv",
        summary
    )

    (OUTPUT / "evaluation_environment.json").write_text(
        json.dumps(runtime_info(), indent=2)
    )

    display_summary(summary)

    print("\nEvaluation complete.")
    print("Models evaluated:", len(records))
    print("Results saved to:", OUTPUT)


if __name__ == "__main__":
    main()
