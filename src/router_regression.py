"""
Regression-based router for AdaptiveRAG.

Instead of classifying queries into discrete classes (VECTOR/GRAPH/HYBRID),
this router predicts the F1 delta between methods:
    delta = graph_f1 - vector_f1

Routing decision:
    - If predicted delta > threshold  → GRAPH
    - If predicted delta < -threshold → VECTOR
    - Otherwise                       → HYBRID (both methods are close)
"""
import json
from typing import Tuple, Optional, Dict, Any, List
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr, spearmanr

from .config import (
    PROCESSED_DATA_DIR, EXPERIMENTS_DIR,
    ROUTER_HIDDEN_DIMS, BATCH_SIZE, LEARNING_RATE,
    NUM_EPOCHS, EARLY_STOPPING_PATIENCE
)
from .features import FeatureExtractor


class RegressionMLP(nn.Module):
    """MLP regressor predicting F1 delta (graph_f1 - vector_f1)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list = None,
        dropout: float = 0.3
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = ROUTER_HIDDEN_DIMS

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        # Single output: predicted delta
        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.forward(x)


class RegressionRouter:
    """Router that uses regression to predict F1 delta for routing decisions."""

    def __init__(self, model_path: Optional[str] = None, threshold: float = 0.05):
        """
        Args:
            model_path: Path to trained model checkpoint.
            threshold: Delta threshold for routing decisions.
                       delta > threshold  → GRAPH
                       delta < -threshold → VECTOR
                       otherwise          → HYBRID
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[RegressionMLP] = None
        self.feature_extractor: Optional[FeatureExtractor] = None
        self.threshold = threshold

        if model_path:
            self.load(model_path)

    def _init_feature_extractor(self):
        if self.feature_extractor is None:
            self.feature_extractor = FeatureExtractor()

    def train(
        self,
        features_file: str = "router_training_features.npy",
        labels_file: str = "training_labels.json",
        val_split: float = 0.2,
        epochs: int = NUM_EPOCHS,
        batch_size: int = BATCH_SIZE,
        learning_rate: float = LEARNING_RATE,
        patience: int = EARLY_STOPPING_PATIENCE,
        save_path: Optional[str] = None,
        hidden_dims: list = None,
        dropout: float = 0.3,
        seed: int = 42
    ) -> Dict[str, Any]:
        """
        Train regression router.

        Args:
            features_file: Path to pre-extracted feature vectors (.npy).
            labels_file: Path to labeled samples JSON (with vector_f1, graph_f1).
            val_split: Fraction for validation.
            save_path: Path to save best model.

        Returns:
            Training results dict.
        """
        # Load features
        features_path = Path(features_file)
        if not features_path.is_absolute():
            features_path = PROCESSED_DATA_DIR / features_file
        X = np.load(features_path)

        # Load labels JSON to extract F1 scores
        labels_path = Path(labels_file)
        if not labels_path.is_absolute():
            labels_path = PROCESSED_DATA_DIR / labels_file
        with open(labels_path, 'r') as f:
            samples = json.load(f)

        # Filter out UNSURE samples (label == -1)
        valid_mask = np.array([s.get("label", -1) >= 0 for s in samples])
        X = X[valid_mask]
        valid_samples = [s for s, v in zip(samples, valid_mask) if v]

        # Compute regression targets: delta = graph_f1 - vector_f1
        deltas = np.array([
            s["graph_f1"] - s["vector_f1"] for s in valid_samples
        ], dtype=np.float32)

        print(f"Data: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"Delta stats: mean={deltas.mean():.4f}, std={deltas.std():.4f}, "
              f"min={deltas.min():.4f}, max={deltas.max():.4f}")

        # Split
        X_train, X_val, y_train, y_val = train_test_split(
            X, deltas, test_size=val_split, random_state=seed
        )
        print(f"Train: {len(X_train)}, Val: {len(X_val)}")

        # Dataloaders
        train_ds = TensorDataset(
            torch.FloatTensor(X_train), torch.FloatTensor(y_train)
        )
        val_ds = TensorDataset(
            torch.FloatTensor(X_val), torch.FloatTensor(y_val)
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size)

        # Model
        input_dim = X.shape[1]
        self.model = RegressionMLP(
            input_dim=input_dim,
            hidden_dims=hidden_dims or ROUTER_HIDDEN_DIMS,
            dropout=dropout
        ).to(self.device)

        print(f"\nModel: {self.model}")
        print(f"Parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        # Training setup
        criterion = nn.MSELoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=patience // 2
        )

        history = {"train_loss": [], "val_loss": [], "val_mae": [], "val_corr": []}
        best_val_loss = float("inf")
        patience_counter = 0

        print("\nStarting training...")

        for epoch in range(epochs):
            # Train
            self.model.train()
            train_loss = 0.0
            for bx, by in train_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                pred = self.model(bx)
                loss = criterion(pred, by)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            train_loss /= len(train_loader)

            # Validate
            self.model.eval()
            val_loss = 0.0
            all_preds, all_targets = [], []
            with torch.no_grad():
                for bx, by in val_loader:
                    bx, by = bx.to(self.device), by.to(self.device)
                    pred = self.model(bx)
                    val_loss += criterion(pred, by).item()
                    all_preds.append(pred.cpu().numpy())
                    all_targets.append(by.cpu().numpy())
            val_loss /= len(val_loader)

            preds_np = np.concatenate(all_preds)
            targets_np = np.concatenate(all_targets)
            val_mae = np.abs(preds_np - targets_np).mean()
            val_corr = float(pearsonr(preds_np, targets_np)[0]) if len(preds_np) > 1 else 0.0

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_mae"].append(float(val_mae))
            history["val_corr"].append(val_corr)

            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                if save_path:
                    self.save(save_path)
                    print(f"Epoch {epoch+1}: val_loss={val_loss:.6f} MAE={val_mae:.4f} "
                          f"r={val_corr:.4f} (best) - saved")
            else:
                patience_counter += 1
                if (epoch + 1) % 5 == 0:
                    print(f"Epoch {epoch+1}: val_loss={val_loss:.6f} MAE={val_mae:.4f} "
                          f"r={val_corr:.4f} (patience {patience_counter}/{patience})")

            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

        # Load best model
        if save_path and Path(save_path).exists():
            self.load(save_path)

        # Final evaluation
        eval_results = self._evaluate_routing(X_val, y_val, valid_samples[-len(X_val):])

        return {
            "history": history,
            "best_val_loss": best_val_loss,
            "eval_results": eval_results,
            "train_size": len(X_train),
            "val_size": len(X_val),
            "input_dim": input_dim,
            "delta_stats": {
                "mean": float(deltas.mean()),
                "std": float(deltas.std()),
                "min": float(deltas.min()),
                "max": float(deltas.max()),
            }
        }

    def _evaluate_routing(
        self,
        X: np.ndarray,
        true_deltas: np.ndarray,
        samples: List[Dict] = None
    ) -> Dict[str, Any]:
        """Evaluate routing accuracy at various thresholds."""
        self.model.eval()
        with torch.no_grad():
            pred_deltas = self.model.predict(
                torch.FloatTensor(X).to(self.device)
            ).cpu().numpy()

        results = {}
        for threshold in [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]:
            pred_decisions = self._deltas_to_decisions(pred_deltas, threshold)
            true_decisions = self._deltas_to_decisions(true_deltas, threshold)

            accuracy = (np.array(pred_decisions) == np.array(true_decisions)).mean()
            results[f"threshold_{threshold:.2f}"] = {
                "accuracy": float(accuracy),
                "pred_distribution": {
                    m: pred_decisions.count(m) for m in ["VECTOR", "GRAPH", "HYBRID"]
                },
                "true_distribution": {
                    m: true_decisions.count(m) for m in ["VECTOR", "GRAPH", "HYBRID"]
                }
            }

        # Correlation metrics
        pearson_r = float(pearsonr(pred_deltas, true_deltas)[0]) if len(pred_deltas) > 1 else 0.0
        spearman_r = float(spearmanr(pred_deltas, true_deltas)[0]) if len(pred_deltas) > 1 else 0.0

        results["correlation"] = {
            "pearson_r": pearson_r,
            "spearman_rho": spearman_r,
            "mae": float(np.abs(pred_deltas - true_deltas).mean()),
            "rmse": float(np.sqrt(((pred_deltas - true_deltas) ** 2).mean())),
        }

        print(f"\n--- Regression Router Evaluation ---")
        print(f"Pearson r: {pearson_r:.4f}")
        print(f"Spearman rho: {spearman_r:.4f}")
        print(f"MAE: {results['correlation']['mae']:.4f}")
        for t_key, t_data in results.items():
            if t_key.startswith("threshold_"):
                print(f"  {t_key}: accuracy={t_data['accuracy']:.4f} "
                      f"pred_dist={t_data['pred_distribution']}")

        return results

    def _deltas_to_decisions(self, deltas: np.ndarray, threshold: float) -> List[str]:
        """Convert delta values to routing decisions."""
        decisions = []
        for d in deltas:
            if d > threshold:
                decisions.append("GRAPH")
            elif d < -threshold:
                decisions.append("VECTOR")
            else:
                decisions.append("HYBRID")
        return decisions

    def route(self, query: str) -> Tuple[str, float]:
        """
        Route a single query.

        Returns:
            Tuple of (routing decision, predicted delta).
        """
        self._init_feature_extractor()
        features = self.feature_extractor.extract_features(query)
        features_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)

        self.model.eval()
        delta = self.model.predict(features_tensor).cpu().item()

        decision = self._deltas_to_decisions(np.array([delta]), self.threshold)[0]
        return decision, delta

    def route_batch(self, queries: List[str]) -> List[Tuple[str, float]]:
        """Route multiple queries."""
        self._init_feature_extractor()
        features = self.feature_extractor.extract_batch(queries, show_progress=False)
        features_tensor = torch.FloatTensor(features).to(self.device)

        self.model.eval()
        deltas = self.model.predict(features_tensor).cpu().numpy()
        decisions = self._deltas_to_decisions(deltas, self.threshold)

        return list(zip(decisions, deltas.tolist()))

    def save(self, path: str):
        save_dict = {
            "model_state": self.model.state_dict(),
            "input_dim": self.model.network[0].in_features,
            "hidden_dims": [
                layer.out_features for layer in self.model.network
                if isinstance(layer, nn.Linear)
            ][:-1],  # Exclude output layer
            "threshold": self.threshold,
        }
        torch.save(save_dict, path)

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model = RegressionMLP(
            input_dim=checkpoint["input_dim"],
            hidden_dims=checkpoint["hidden_dims"]
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.threshold = checkpoint.get("threshold", 0.05)
        print(f"Regression router loaded from {path} (threshold={self.threshold})")


def train_regression_router(
    features_file: str = "router_training_features.npy",
    labels_file: str = "training_labels.json",
    model_name: str = "regression_router.pt",
    exp_dir: str = None,
    threshold: float = 0.05,
    seed: int = 42
) -> RegressionRouter:
    """Convenience function to train a regression router."""
    from datetime import datetime

    router = RegressionRouter(threshold=threshold)

    if exp_dir:
        base_dir = EXPERIMENTS_DIR / exp_dir
    else:
        base_dir = EXPERIMENTS_DIR / "checkpoints"
    base_dir.mkdir(parents=True, exist_ok=True)

    model_path = base_dir / model_name

    results = router.train(
        features_file=features_file,
        labels_file=labels_file,
        save_path=str(model_path),
        seed=seed
    )

    # Save results
    results_path = base_dir / "regression_training_results.json"
    output = {
        "model_path": str(model_path),
        "trained_at": datetime.now().isoformat(),
        "threshold": threshold,
        "seed": seed,
        "best_val_loss": results["best_val_loss"],
        "train_size": results["train_size"],
        "val_size": results["val_size"],
        "input_dim": results["input_dim"],
        "delta_stats": results["delta_stats"],
        "eval_results": results["eval_results"],
        "history": results["history"],
    }
    with open(results_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    return router


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train regression-based router")
    parser.add_argument("--features", type=str, default="router_training_features.npy")
    parser.add_argument("--labels", type=str, default="training_labels.json")
    parser.add_argument("--exp-dir", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test", type=str, default=None, help="Test query")
    parser.add_argument("--model", type=str, default=None, help="Load model for testing")

    args = parser.parse_args()

    if args.test and args.model:
        router = RegressionRouter(args.model, threshold=args.threshold)
        decision, delta = router.route(args.test)
        print(f"Query: {args.test}")
        print(f"Decision: {decision} (delta={delta:.4f}, threshold={args.threshold})")
    else:
        features_file = args.features
        labels_file = args.labels
        if args.exp_dir:
            features_file = str(EXPERIMENTS_DIR / args.exp_dir / features_file)
        train_regression_router(
            features_file=features_file,
            labels_file=labels_file,
            exp_dir=args.exp_dir,
            threshold=args.threshold,
            seed=args.seed
        )
