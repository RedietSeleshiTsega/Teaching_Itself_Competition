import math
import torch


def verification_scores(
    probabilities,
    method,
    seed=0,
    view_probabilities=None,
    ensemble_probabilities=None
):
    probabilities = probabilities.detach().cpu()

    confidence, labels = probabilities.max(dim=1)

    # 1. Random selection
    if method == "random":
        generator = torch.Generator().manual_seed(seed)

        scores = torch.rand(
            len(probabilities),
            generator=generator
        )

    # 2. Maximum confidence
    elif method == "confidence":
        scores = confidence

    # 3. Margin between the two highest probabilities
    elif method == "margin":
        top_two = probabilities.topk(2, dim=1).values

        scores = top_two[:, 0] - top_two[:, 1]

    # 4. Negative entropy
    elif method == "entropy":
        p = probabilities.clamp_min(1e-12)

        entropy = -(p * p.log()).sum(dim=1)

        scores = -entropy

    # 5. Augmentation agreement
    elif method == "augmentation":

        if view_probabilities is None:
            raise ValueError(
                "Augmented predictions are required."
            )

        scores = agreement_scores(
            labels,
            view_probabilities
        )

    # 6. Ensemble agreement
    elif method == "ensemble":

        if ensemble_probabilities is None:
            raise ValueError(
                "Ensemble predictions are required."
            )

        scores = agreement_scores(
            labels,
            ensemble_probabilities
        )

    else:
        raise ValueError(f"Unknown filter: {method}")

    return labels, scores


def agreement_scores(labels, extra_probabilities):
    extra = extra_probabilities.detach().cpu()

    predictions = extra.argmax(dim=2)

    agreement = (
        predictions == labels.unsqueeze(0)
    ).sum(dim=0).float()

    label_indices = labels[None, :, None].expand(
        extra.shape[0], -1, 1
    )

    mean_support = extra.gather(
        2, label_indices
    ).squeeze(-1).mean(dim=0)

    # Agreement is the primary ranking signal.
    # Probability support breaks agreement ties.
    return agreement + 0.5 * mean_support


def select_pseudo_labels(
    probabilities,
    method,
    count,
    seed=0,
    class_cap=False,
    cap_factor=1.25,
    view_probabilities=None,
    ensemble_probabilities=None
):
    labels, scores = verification_scores(
        probabilities=probabilities,
        method=method,
        seed=seed,
        view_probabilities=view_probabilities,
        ensemble_probabilities=ensemble_probabilities
    )

    if not 0 < count <= len(labels):
        raise ValueError("Invalid acceptance count.")

    num_classes = probabilities.shape[1]

    ranked = torch.argsort(
        scores,
        descending=True,
        stable=True
    )

    requested_cap = None
    effective_cap = None

    if not class_cap:

        selected = ranked[:count]

    else:

        requested_cap = math.ceil(
            cap_factor * count / num_classes
        )

        class_counts = torch.bincount(
            labels,
            minlength=num_classes
        )

        effective_cap = requested_cap

        # Relax the cap only when necessary to preserve
        # the exact matched acceptance count.
        while torch.minimum(
            class_counts,
            torch.full_like(class_counts, effective_cap)
        ).sum().item() < count:
            effective_cap += 1

        candidates = []

        for class_id in range(num_classes):

            class_ranked = ranked[
                labels[ranked] == class_id
            ]

            candidates.append(
                class_ranked[:effective_cap]
            )

        candidates = torch.cat(candidates)

        rank_positions = torch.empty_like(ranked)

        rank_positions[ranked] = torch.arange(
            len(ranked)
        )

        candidate_order = torch.argsort(
            rank_positions[candidates]
        )

        selected = candidates[candidate_order[:count]]

    return {
        "indices": selected,
        "pseudo_labels": labels[selected],
        "scores": scores[selected],
        "accepted_count": len(selected),
        "requested_cap": requested_cap,
        "effective_cap": effective_cap,
        "class_counts": torch.bincount(
            labels[selected],
            minlength=num_classes
        )
    }


if __name__ == "__main__":

    torch.manual_seed(42)

    probabilities = torch.randn(120, 10).softmax(dim=1)

    extra_predictions = torch.stack([
        probabilities,
        torch.randn(120, 10).softmax(dim=1)
    ])

    methods = [
        "random",
        "confidence",
        "margin",
        "entropy",
        "augmentation",
        "ensemble"
    ]

    for method in methods:

        for cap in [False, True]:

            result = select_pseudo_labels(
                probabilities=probabilities,
                method=method,
                count=30,
                seed=42,
                class_cap=cap,
                view_probabilities=extra_predictions,
                ensemble_probabilities=extra_predictions
            )

            assert result["accepted_count"] == 30

            assert len(
                result["indices"].unique()
            ) == 30

            print(
                method,
                "| Class cap:", cap,
                "| Accepted:", result["accepted_count"],
                "| Distribution:",
                result["class_counts"].tolist()
            )

    print("\nAll filter smoke tests passed.")