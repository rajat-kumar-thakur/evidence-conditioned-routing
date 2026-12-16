"""
Train the four sklearn routers on the BINARY labels and the published 2,977/745 split.

The stored results_*.json files in experiments/5k_v2/ come from three-class models (VECTOR/GRAPH/HYBRID,
split stratified on the three-class label), so they cannot be compared with the binary routers. This
script reuses AdaptiveRouter.train_sklearn unchanged with the binary labels; its split
(train_test_split(test_size=0.2, random_state=42, stratify=y)) is the published binary split.

Usage: python -m scripts.train_binary_sklearn
Writes: experiments/5k_v2_binary_sklearn/results_<Classifier>.json and model_<Classifier>.joblib
"""
from src.config import EXPERIMENTS_DIR
from src.router import AdaptiveRouter


def main() -> None:
    src = EXPERIMENTS_DIR / "5k_v2"
    out = EXPERIMENTS_DIR / "5k_v2_binary_sklearn"
    out.mkdir(parents=True, exist_ok=True)
    AdaptiveRouter().train_sklearn(
        features_file=str(src / "router_training_features.npy"),  # absolute paths override PROCESSED_DATA_DIR
        labels_file=str(src / "router_binary_labels.npy"),
        save_dir=str(out),
    )


if __name__ == "__main__":
    main()
