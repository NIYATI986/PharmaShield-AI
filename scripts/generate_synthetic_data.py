"""
Synthetic Training Data Generator

Why synthetic data?
There is no public, labelled, large-scale dataset of genuine vs counterfeit
medicine packaging (for obvious regulatory/legal reasons -- manufacturers do
not publish counterfeit reference images). Phase 3 of the design doc
explicitly calls out "how to create my own dataset if public datasets are
insufficient" -- the answer used here is: model the *same 8 verification
features* that the real pipeline produces (text match, batch validity,
expiry validity, manufacturer trust, image quality, color similarity, logo
similarity, barcode validity), and simulate realistic joint distributions
for genuine vs counterfeit classes based on domain knowledge:

  - Genuine products: high scores across all features, small realistic noise
    (e.g. occasional bad phone photo -> lower image_quality even for a real
    product).
  - Counterfeits: at least 2-4 features degraded, but *not all* (a good
    counterfeit fakes some signals well -- e.g. copies the color scheme
    perfectly but fails batch-number validation or barcode structure).

This produces a dataset that is learnable but not trivially separable,
which is realistic and lets us demonstrate every stage of an ML pipeline
(EDA, class imbalance handling, model comparison, calibration, SHAP
explainability) on data whose ground truth we control completely for
teaching/demo purposes. In production this synthetic model is replaced by
real labelled samples collected from regulatory seizures + verified genuine
stock photography.
"""

import numpy as np
import pandas as pd

FEATURES = [
    "text_match_score", "batch_validity", "expiry_validity",
    "manufacturer_trust", "image_quality_score", "packaging_similarity",
    "logo_seal_integrity", "barcode_qr_validity",
]


def _beta(mean, concentration, size, rng):
    """Sample from a Beta distribution parameterized by mean and
    concentration so we can control both center and spread intuitively."""
    a = mean * concentration
    b = (1 - mean) * concentration
    return rng.beta(max(a, 0.1), max(b, 0.1), size)


def generate(n_genuine: int = 2500, n_counterfeit: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []

    # Genuine class: generally high scores, realistic noisy spread 
    for _ in range(n_genuine):
        row = {f: _beta(0.82, 10, 1, rng)[0] for f in FEATURES}
        # occasional real-world noise: bad photo, worn packaging, one bad scan
        if rng.random() < 0.18:
            row["image_quality_score"] = _beta(0.5, 6, 1, rng)[0]
        if rng.random() < 0.10:
            row["packaging_similarity"] = _beta(0.55, 8, 1, rng)[0]
        if rng.random() < 0.08:
            weak_feat = rng.choice(FEATURES)
            row[weak_feat] = _beta(0.45, 6, 1, rng)[0]
        row["label"] = 0  # genuine
        rows.append(row)

    # Counterfeit class: baseline overlaps with genuine, but several
    # signals degraded : a *good* counterfeit fakes some signals well 
    for _ in range(n_counterfeit):
        row = {f: _beta(0.68, 9, 1, rng)[0] for f in FEATURES}  # baseline: decent fake
        n_degraded = rng.integers(2, 5)
        degraded_features = rng.choice(FEATURES, size=n_degraded, replace=False)
        for f in degraded_features:
            row[f] = _beta(0.28, 7, 1, rng)[0]
        # occasional very good counterfeit (only 1 tell) -- realistic hard case
        if rng.random() < 0.10:
            row = {f: _beta(0.75, 12, 1, rng)[0] for f in FEATURES}
            tell = rng.choice(FEATURES)
            row[tell] = _beta(0.20, 8, 1, rng)[0]
        row["label"] = 1  # counterfeit
        rows.append(row)

    df = pd.DataFrame(rows)

    # Label noise: ~3% mislabeled to simulate imperfect ground truth
    # (e.g. borderline regulatory judgement calls) , makes 100% accuracy
    # impossible and the ML comparison meaningful.
    flip_idx = rng.choice(df.index, size=int(0.03 * len(df)), replace=False)
    df.loc[flip_idx, "label"] = 1 - df.loc[flip_idx, "label"]

    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # shuffle
    df[FEATURES] = df[FEATURES].clip(0, 1)
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv("data/synthetic_training_data.csv", index=False)
    print(f"Generated {len(df)} rows -> data/synthetic_training_data.csv")
    print(df["label"].value_counts())
