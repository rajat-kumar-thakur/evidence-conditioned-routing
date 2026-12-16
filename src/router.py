"""
AdaptiveRAG Router - MLP classifier to predict optimal retrieval method.
Supports both PyTorch MLP and sklearn tree-based classifiers.
"""
import json
import joblib
from typing import Tuple, Optional, Dict, Any, List, TYPE_CHECKING
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from .config import (
    PROCESSED_DATA_DIR, EXPERIMENTS_DIR,
    ROUTER_HIDDEN_DIMS, NUM_CLASSES, NUM_CLASSES_BINARY, BINARY_LABEL_NAMES,
    BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS, EARLY_STOPPING_PATIENCE
)

if TYPE_CHECKING:  # spaCy + sentence-transformers are only needed for live feature extraction
    from .features import FeatureExtractor


class RouterMLP(nn.Module):
    """MLP classifier for routing decisions."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list = ROUTER_HIDDEN_DIMS,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.4
    ):
        """
        Initialize router MLP.

        Args:
            input_dim: Input feature dimension (embedding + complexity)
            hidden_dims: List of hidden layer dimensions
            num_classes: Number of output classes (VECTOR, GRAPH, HYBRID)
            dropout: Dropout rate
        """
        super().__init__()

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

        layers.append(nn.Linear(prev_dim, num_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.network(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predicted class."""
        with torch.no_grad():
            logits = self.forward(x)
            return torch.argmax(logits, dim=1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get class probabilities."""
        with torch.no_grad():
            logits = self.forward(x)
            return torch.softmax(logits, dim=1)


class AdaptiveRouter:
    """High-level router interface for AdaptiveRAG."""

    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize router.

        Args:
            model_path: Path to trained model (optional)
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[RouterMLP] = None
        self.feature_extractor: Optional["FeatureExtractor"] = None
        self.label_names = ["VECTOR", "GRAPH", "HYBRID"]

        if model_path:
            self.load(model_path)

    def _init_feature_extractor(self):
        """Lazy initialization of feature extractor."""
        if self.feature_extractor is None:
            from .features import FeatureExtractor
            self.feature_extractor = FeatureExtractor()

    def train(
        self,
        features_file: str = "router_training_features.npy",
        labels_file: str = "router_training_labels.npy",
        val_split: float = 0.2,
        epochs: int = NUM_EPOCHS,
        batch_size: int = BATCH_SIZE,
        learning_rate: float = LEARNING_RATE,
        patience: int = EARLY_STOPPING_PATIENCE,
        save_path: Optional[str] = None,
        balance: bool = False,
        oversample: bool = False,
        use_smote: bool = False,
        use_focal_loss: bool = False,
        focal_gamma: float = 2.0,
        seed: int = 42,
        num_classes: int = NUM_CLASSES,
        hidden_dims: list = None,
        dropout: float = 0.4
    ) -> Dict[str, Any]:
        """
        Train the router model.

        Args:
            features_file: Path to features numpy file
            labels_file: Path to labels numpy file
            val_split: Validation split ratio
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            patience: Early stopping patience
            save_path: Path to save best model
            balance: If True, downsample majority classes to match the smallest class
            oversample: If True, duplicate minority samples to match majority
            use_smote: If True, use SMOTE for synthetic minority oversampling
            use_focal_loss: If True, use Focal Loss instead of CrossEntropyLoss
            focal_gamma: Gamma parameter for Focal Loss
            seed: Random seed for reproducibility
            num_classes: Number of output classes
            hidden_dims: Hidden layer dimensions (overrides config)
            dropout: Dropout rate

        Returns:
            Training history dict
        """
        # Load data
        features_path = PROCESSED_DATA_DIR / features_file
        labels_path = PROCESSED_DATA_DIR / labels_file

        print(f"Loading features from {features_path}")
        X = np.load(features_path)
        y = np.load(labels_path)

        print(f"Data shape: X={X.shape}, y={y.shape}")

        n_classes = num_classes

        # Update label names for binary classification
        if n_classes == 2:
            self.label_names = BINARY_LABEL_NAMES
        else:
            self.label_names = ["VECTOR", "GRAPH", "HYBRID"][:n_classes]

        # Balance classes by downsampling to smallest class count
        if balance:
            class_counts_orig = np.bincount(y, minlength=n_classes)
            min_count = int(min(c for c in class_counts_orig if c > 0))
            print(f"\nBalancing: downsampling all classes to {min_count} samples each")
            print(f"  Before: {dict(enumerate(class_counts_orig.tolist()))}")

            balanced_indices = []
            rng = np.random.RandomState(seed)
            for cls in range(n_classes):
                cls_indices = np.where(y == cls)[0]
                if len(cls_indices) > min_count:
                    cls_indices = rng.choice(cls_indices, min_count, replace=False)
                balanced_indices.extend(cls_indices)

            balanced_indices = np.array(sorted(balanced_indices))
            X = X[balanced_indices]
            y = y[balanced_indices]
            print(f"  After: {dict(enumerate(np.bincount(y, minlength=n_classes).tolist()))}")
            print(f"  Total: {len(y)} samples (was {sum(class_counts_orig)})")

        # Split data (BEFORE oversampling so validation stays clean)
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=val_split, random_state=seed, stratify=y
        )

        print(f"Train: {len(X_train)}, Val: {len(X_val)}")

        # Oversample minority classes in training set to match majority
        if oversample and not use_smote:
            class_counts_train = np.bincount(y_train, minlength=n_classes)
            max_count = int(max(class_counts_train))
            print(f"\nOversampling training set to {max_count} per class")
            print(f"  Before: {dict(enumerate(class_counts_train.tolist()))}")

            rng = np.random.RandomState(seed)
            oversampled_X, oversampled_y = [], []
            for cls in range(n_classes):
                cls_mask = y_train == cls
                cls_X = X_train[cls_mask]
                cls_count = len(cls_X)
                if cls_count == 0:
                    continue
                oversampled_X.append(cls_X)
                oversampled_y.append(y_train[cls_mask])
                # Duplicate to reach max_count
                if cls_count < max_count:
                    extra = max_count - cls_count
                    extra_idx = rng.choice(cls_count, extra, replace=True)
                    oversampled_X.append(cls_X[extra_idx])
                    oversampled_y.append(np.full(extra, cls, dtype=np.int64))

            X_train = np.concatenate(oversampled_X)
            y_train = np.concatenate(oversampled_y)
            # Shuffle
            perm = rng.permutation(len(X_train))
            X_train = X_train[perm]
            y_train = y_train[perm]
            print(f"  After: {dict(enumerate(np.bincount(y_train, minlength=n_classes).tolist()))}")
            print(f"  Train size: {len(X_train)} (val unchanged: {len(X_val)})")

        # SMOTE: Synthetic Minority Over-sampling Technique
        if use_smote:
            try:
                from imblearn.over_sampling import SMOTE
                print(f"\nApplying SMOTE to training data...")
                print(f"  Before: {dict(enumerate(np.bincount(y_train, minlength=n_classes).tolist()))}")
                smote = SMOTE(random_state=seed)
                X_train, y_train = smote.fit_resample(X_train, y_train)
                print(f"  After:  {dict(enumerate(np.bincount(y_train, minlength=n_classes).tolist()))}")
                print(f"  Train size: {len(X_train)} (val unchanged: {len(X_val)})")
            except ImportError:
                print("WARNING: imbalanced-learn not installed. Skipping SMOTE.")
                print("  Install with: pip install imbalanced-learn")

        # Create dataloaders
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train),
            torch.LongTensor(y_train)
        )
        val_dataset = TensorDataset(
            torch.FloatTensor(X_val),
            torch.LongTensor(y_val)
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)

        # Initialize model
        input_dim = X.shape[1]
        self.model = RouterMLP(
            input_dim=input_dim,
            hidden_dims=hidden_dims or ROUTER_HIDDEN_DIMS,
            num_classes=n_classes,
            dropout=dropout
        ).to(self.device)

        print(f"\nModel architecture:")
        print(self.model)
        print(f"\nParameters: {sum(p.numel() for p in self.model.parameters()):,}")

        # Compute class weights for imbalanced data
        class_counts = np.bincount(y_train, minlength=n_classes)
        if (class_counts == 0).any():
            print(f"WARNING: Some classes have zero samples in training split: {class_counts}")
        safe_counts = np.maximum(class_counts, 1)
        class_weights = len(y_train) / (n_classes * safe_counts + 1e-6)
        class_weights = torch.FloatTensor(class_weights).to(self.device)
        print(f"\nClass weights: {class_weights.cpu().numpy()}")

        # Training setup — choose loss function
        if use_focal_loss:
            from .losses import FocalLoss
            criterion = FocalLoss(alpha=class_weights, gamma=focal_gamma)
            print(f"Using Focal Loss (gamma={focal_gamma})")
        else:
            criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=patience//2
        )

        # Training loop
        history = {
            "train_loss": [], "val_loss": [],
            "train_acc": [], "val_acc": []
        }

        best_val_acc = 0.0
        patience_counter = 0

        print("\n" + "="*50)
        print("Starting training...")
        print("="*50 + "\n")

        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                train_total += batch_y.size(0)
                train_correct += (predicted == batch_y).sum().item()

            train_loss /= len(train_loader)
            train_acc = train_correct / train_total

            # Validation
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)

                    outputs = self.model(batch_x)
                    loss = criterion(outputs, batch_y)

                    val_loss += loss.item()
                    _, predicted = torch.max(outputs, 1)
                    val_total += batch_y.size(0)
                    val_correct += (predicted == batch_y).sum().item()

            val_loss /= len(val_loader)
            val_acc = val_correct / val_total

            # Update history
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)

            # Learning rate scheduling
            scheduler.step(val_acc)

            # Early stopping check
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                if save_path:
                    self.save(save_path)
                    print(f"Epoch {epoch+1}: val_acc={val_acc:.4f} (best) - saved")
            else:
                patience_counter += 1
                print(f"Epoch {epoch+1}: val_acc={val_acc:.4f} (patience {patience_counter}/{patience})")

            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{epochs}: train_loss={train_loss:.4f}, "
                      f"train_acc={train_acc:.4f}, val_acc={val_acc:.4f}")

        print("\n" + "="*50)
        print(f"Training complete! Best val_acc: {best_val_acc:.4f}")
        print("="*50)

        # Load best model if saved
        if save_path and Path(save_path).exists():
            self.load(save_path)

        # Final evaluation on validation set
        print("\n--- Validation Set Results ---")
        eval_results = self.evaluate(X_val, y_val)

        # Also evaluate on training set
        print("\n--- Training Set Results ---")
        train_eval = self.evaluate(X_train, y_train)

        label_names_used = self.label_names[:n_classes]
        return {
            "history": history,
            "val_eval": eval_results,
            "train_eval": train_eval,
            "class_weights": class_weights.cpu().numpy().tolist(),
            "train_size": len(X_train),
            "val_size": len(X_val),
            "input_dim": input_dim,
            "train_label_dist": {label_names_used[i]: int(c) for i, c in enumerate(class_counts)},
            "seed": seed,
            "use_smote": use_smote,
            "use_focal_loss": use_focal_loss,
            "focal_gamma": focal_gamma if use_focal_loss else None,
        }

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate model on test data.

        Returns:
            Dict with accuracy, classification report, and confusion matrix
        """
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)

        with torch.no_grad():
            predictions = self.model.predict(X_tensor).cpu().numpy()

        # Classification report
        report_str = classification_report(
            y, predictions,
            target_names=self.label_names
        )
        report_dict = classification_report(
            y, predictions,
            target_names=self.label_names,
            output_dict=True
        )
        print("\nClassification Report:")
        print(report_str)

        # Confusion matrix
        cm = confusion_matrix(y, predictions)
        print("Confusion Matrix:")
        print(cm)

        accuracy = (predictions == y).mean()

        return {
            "accuracy": float(accuracy),
            "classification_report": report_dict,
            "confusion_matrix": cm.tolist(),
            "predictions": predictions.tolist(),
        }

    def train_sklearn(
        self,
        features_file: str = "router_training_features.npy",
        labels_file: str = "router_training_labels.npy",
        val_split: float = 0.2,
        save_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Train multiple sklearn classifiers, evaluate each, save individual results.

        Classifiers: LogisticRegression, LinearSVC, RandomForest, GradientBoosting
        All use class_weight="balanced" or equivalent sample weighting.
        Each classifier's metrics are saved as a separate JSON file.
        """
        # Load data
        features_path = PROCESSED_DATA_DIR / features_file
        labels_path = PROCESSED_DATA_DIR / labels_file

        print(f"Loading features from {features_path}")
        X = np.load(features_path)
        y = np.load(labels_path)
        print(f"Data shape: X={X.shape}, y={y.shape}")

        # Split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=val_split, random_state=42, stratify=y
        )
        print(f"Train: {len(X_train)}, Val: {len(X_val)}")

        # Detect number of classes from data
        n_classes = int(y.max()) + 1
        if n_classes == 2:
            self.label_names = BINARY_LABEL_NAMES
        else:
            self.label_names = ["VECTOR", "GRAPH", "HYBRID"][:n_classes]

        # Label distribution
        class_counts = np.bincount(y_train, minlength=n_classes)
        print(f"Train distribution: { {self.label_names[i]: int(c) for i, c in enumerate(class_counts)} }")

        # Standardize features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        # Sample weights for classifiers that don't support class_weight
        weight_per_class = len(y_train) / (n_classes * np.maximum(class_counts, 1))
        sample_weights = np.array([weight_per_class[label] for label in y_train])

        # Define classifiers
        classifiers = {
            "LogisticRegression": LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                C=1.0,
                random_state=42,
            ),
            "LinearSVC": CalibratedClassifierCV(
                LinearSVC(
                    class_weight="balanced",
                    max_iter=2000,
                    C=1.0,
                    random_state=42,
                ),
                cv=3,
            ),
            "RandomForest": RandomForestClassifier(
                n_estimators=500,
                max_depth=20,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
            "GradientBoosting": GradientBoostingClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                min_samples_leaf=5,
                random_state=42,
            ),
        }

        # Track which classifiers need sample_weight for fit()
        needs_sample_weight = {"GradientBoosting"}

        best_name = None
        best_clf = None
        best_val_macro_f1 = 0.0
        all_results = {}

        save_path = Path(save_dir) if save_dir else None

        for name, clf in classifiers.items():
            print(f"\n{'='*50}")
            print(f"Training {name}...")
            print(f"{'='*50}")

            if name in needs_sample_weight:
                clf.fit(X_train_scaled, y_train, sample_weight=sample_weights)
            else:
                clf.fit(X_train_scaled, y_train)

            # Evaluate on validation
            val_pred = clf.predict(X_val_scaled)
            val_acc = float((val_pred == y_val).mean())

            report_str = classification_report(
                y_val, val_pred, target_names=self.label_names, zero_division=0
            )
            report_dict = classification_report(
                y_val, val_pred, target_names=self.label_names,
                output_dict=True, zero_division=0
            )
            cm = confusion_matrix(y_val, val_pred)
            val_macro_f1 = float(report_dict["macro avg"]["f1-score"])

            print(f"\n--- {name} Validation Results ---")
            print(f"Accuracy: {val_acc:.4f}  |  Macro F1: {val_macro_f1:.4f}")
            print(f"\nClassification Report:\n{report_str}")
            print(f"Confusion Matrix:\n{cm}")

            # Evaluate on training set
            train_pred = clf.predict(X_train_scaled)
            train_acc = float((train_pred == y_train).mean())
            train_report = classification_report(
                y_train, train_pred, target_names=self.label_names,
                output_dict=True, zero_division=0
            )
            print(f"\n--- {name} Training Results ---")
            print(f"Train accuracy: {train_acc:.4f}")

            result_entry = {
                "method": name,
                "val_accuracy": val_acc,
                "val_macro_f1": val_macro_f1,
                "train_accuracy": train_acc,
                "val_per_class": {
                    cls_name: {
                        "precision": report_dict[cls_name]["precision"],
                        "recall": report_dict[cls_name]["recall"],
                        "f1": report_dict[cls_name]["f1-score"],
                        "support": report_dict[cls_name]["support"],
                    }
                    for cls_name in self.label_names
                },
                "confusion_matrix": cm.tolist(),
                "val_report_full": report_dict,
                "train_report_full": train_report,
            }
            all_results[name] = result_entry

            # Save individual classifier results
            if save_path:
                clf_results_path = save_path / f"results_{name}.json"
                with open(clf_results_path, 'w') as f:
                    json.dump(result_entry, f, indent=2)
                print(f"  -> Saved to {clf_results_path}")

                # Save model
                clf_model_path = save_path / f"model_{name}.joblib"
                joblib.dump({
                    "classifier": clf, "scaler": scaler,
                    "classifier_name": name, "input_dim": X.shape[1],
                    "label_names": self.label_names,
                }, clf_model_path)

            # Track best by macro F1 (not accuracy — accuracy is misleading with imbalance)
            if val_macro_f1 > best_val_macro_f1:
                best_val_macro_f1 = val_macro_f1
                best_name = name
                best_clf = clf

        print(f"\n{'='*50}")
        print(f"Best classifier (by macro F1): {best_name} (macro_f1={best_val_macro_f1:.4f})")
        print(f"{'='*50}")

        # Store for inference
        self._sklearn_clf = best_clf
        self._sklearn_scaler = scaler
        self._use_sklearn = True

        return {
            "best_classifier": best_name,
            "best_val_macro_f1": best_val_macro_f1,
            "all_results": all_results,
            "train_size": len(X_train),
            "val_size": len(X_val),
            "input_dim": X.shape[1],
            "train_label_dist": {self.label_names[i]: int(c) for i, c in enumerate(class_counts)},
        }

    def route(self, query: str) -> Tuple[str, np.ndarray]:
        """
        Route a single query.

        Args:
            query: Input query string

        Returns:
            Tuple of (routing decision, class probabilities)
        """
        self._init_feature_extractor()

        features = self.feature_extractor.extract_features(query)
        features_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)

        self.model.eval()
        probs = self.model.predict_proba(features_tensor).cpu().numpy()[0]
        prediction = np.argmax(probs)

        return self.label_names[prediction], probs

    def route_batch(self, queries: List[str]) -> List[Tuple[str, np.ndarray]]:
        """Route multiple queries."""
        self._init_feature_extractor()

        features = self.feature_extractor.extract_batch(queries, show_progress=False)
        features_tensor = torch.FloatTensor(features).to(self.device)

        self.model.eval()
        probs = self.model.predict_proba(features_tensor).cpu().numpy()
        predictions = np.argmax(probs, axis=1)

        return [(self.label_names[p], probs[i]) for i, p in enumerate(predictions)]

    def save(self, path: str):
        """Save model to file."""
        # Infer num_classes from the final linear layer's output dimension
        last_linear = self.model.network[-1]
        n_classes = last_linear.out_features
        save_dict = {
            "model_state": self.model.state_dict(),
            "input_dim": self.model.network[0].in_features,
            "hidden_dims": ROUTER_HIDDEN_DIMS,
            "num_classes": n_classes
        }
        torch.save(save_dict, path)
        print(f"Model saved to {path}")

    def load(self, path: str):
        """Load model from file."""
        checkpoint = torch.load(path, map_location=self.device)

        self.model = RouterMLP(
            input_dim=checkpoint["input_dim"],
            hidden_dims=checkpoint["hidden_dims"],
            num_classes=checkpoint["num_classes"]
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

        # Set label names based on num_classes
        n_classes = checkpoint["num_classes"]
        if n_classes == 2:
            self.label_names = BINARY_LABEL_NAMES
        else:
            self.label_names = ["VECTOR", "GRAPH", "HYBRID"][:n_classes]

        print(f"Model loaded from {path} (classes={n_classes}: {self.label_names})")


def train_router(
    features_file: str = "router_training_features.npy",
    labels_file: str = "router_training_labels.npy",
    model_name: str = "router_model.pt",
    exp_dir: str = None,
    balance: bool = False,
    oversample: bool = False,
    use_smote: bool = False,
    use_focal_loss: bool = False,
    focal_gamma: float = 2.0,
    seed: int = 42,
    num_classes: int = NUM_CLASSES,
    hidden_dims: list = None,
    dropout: float = 0.4
) -> AdaptiveRouter:
    """
    Convenience function to train router.

    Returns:
        Trained AdaptiveRouter instance
    """
    router = AdaptiveRouter()

    if exp_dir:
        base_dir = EXPERIMENTS_DIR / exp_dir
    else:
        base_dir = EXPERIMENTS_DIR / "checkpoints"
    base_dir.mkdir(parents=True, exist_ok=True)

    model_path = base_dir / model_name

    train_output = router.train(
        features_file=features_file,
        labels_file=labels_file,
        save_path=str(model_path),
        balance=balance,
        oversample=oversample,
        use_smote=use_smote,
        use_focal_loss=use_focal_loss,
        focal_gamma=focal_gamma,
        seed=seed,
        num_classes=num_classes,
        hidden_dims=hidden_dims,
        dropout=dropout
    )

    history = train_output["history"]

    # Save training results with all metrics
    import json
    from datetime import datetime

    # Derive results filename from model name to avoid overwriting
    _stem = Path(model_name).stem  # e.g. "router_model_smote"
    _suffix = _stem.replace("router_model", "").strip("_")  # e.g. "smote"
    if _suffix:
        results_path = base_dir / f"training_results_{_suffix}.json"
    else:
        results_path = base_dir / "training_results.json"
    results = {
        "model_path": str(model_path),
        "trained_at": datetime.now().isoformat(),
        "best_val_acc": max(history["val_acc"]) if history["val_acc"] else 0,
        "epochs_trained": len(history["train_loss"]),
        "final_train_loss": history["train_loss"][-1] if history["train_loss"] else 0,
        "final_val_acc": history["val_acc"][-1] if history["val_acc"] else 0,
        "train_size": train_output["train_size"],
        "val_size": train_output["val_size"],
        "input_dim": train_output["input_dim"],
        "class_weights": train_output["class_weights"],
        "train_label_distribution": train_output["train_label_dist"],
        "training_config": {
            "hidden_dims": hidden_dims or ROUTER_HIDDEN_DIMS,
            "num_classes": num_classes,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "max_epochs": NUM_EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "optimizer": "AdamW",
            "weight_decay": 0.01,
            "dropout": dropout,
            "balance": balance,
            "oversample": oversample,
            "use_smote": use_smote,
            "use_focal_loss": use_focal_loss,
            "focal_gamma": focal_gamma if use_focal_loss else None,
            "seed": seed,
        },
        "val_classification_report": train_output["val_eval"]["classification_report"],
        "val_confusion_matrix": train_output["val_eval"]["confusion_matrix"],
        "train_classification_report": train_output["train_eval"]["classification_report"],
        "train_confusion_matrix": train_output["train_eval"]["confusion_matrix"],
        "history": history,
    }
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nTraining results saved to: {results_path}")

    return router


def train_sklearn_router(
    features_file: str = "router_training_features.npy",
    labels_file: str = "router_training_labels.npy",
    exp_dir: str = None,
) -> AdaptiveRouter:
    """
    Train sklearn-based router (LR, SVC, RF, GBT — picks best by macro F1).
    Each classifier's metrics are saved as separate JSON files.
    """
    router = AdaptiveRouter()

    if exp_dir:
        base_dir = EXPERIMENTS_DIR / exp_dir
    else:
        base_dir = EXPERIMENTS_DIR / "checkpoints"
    base_dir.mkdir(parents=True, exist_ok=True)

    train_output = router.train_sklearn(
        features_file=features_file,
        labels_file=labels_file,
        save_dir=str(base_dir),
    )

    # Save summary
    from datetime import datetime
    summary_path = base_dir / "sklearn_summary.json"
    summary = {
        "trained_at": datetime.now().isoformat(),
        "best_classifier": train_output["best_classifier"],
        "best_val_macro_f1": train_output["best_val_macro_f1"],
        "train_size": train_output["train_size"],
        "val_size": train_output["val_size"],
        "input_dim": train_output["input_dim"],
        "train_label_distribution": train_output["train_label_dist"],
        "classifiers_tested": list(train_output["all_results"].keys()),
    }
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to: {summary_path}")

    return router


def train_binary_router(
    features_file: str = "router_training_features.npy",
    labels_file: str = "router_binary_labels.npy",
    model_name: str = "router_binary.pt",
    exp_dir: str = None,
    use_smote: bool = False,
    use_focal_loss: bool = False,
    focal_gamma: float = 2.0,
    seed: int = 42,
    hidden_dims: list = None,
    dropout: float = 0.4,
) -> AdaptiveRouter:
    """Train binary classification router (VECTOR_SUFFICIENT vs GRAPH_NEEDED)."""
    return train_router(
        features_file=features_file,
        labels_file=labels_file,
        model_name=model_name,
        exp_dir=exp_dir,
        use_smote=use_smote,
        use_focal_loss=use_focal_loss,
        focal_gamma=focal_gamma,
        seed=seed,
        num_classes=NUM_CLASSES_BINARY,
        hidden_dims=hidden_dims,
        dropout=dropout,
    )


def evaluate_threshold_sweep(
    model_path: str,
    features_file: str,
    labels_file: str,
    thresholds: list = None,
    exp_dir: str = None,
) -> dict:
    """
    Evaluate a trained binary router at multiple probability thresholds.

    Instead of argmax (threshold=0.5), sweep thresholds on p(GRAPH_NEEDED)
    to find the best operating point. This gives a regression-like
    cost-accuracy tradeoff.

    Args:
        model_path: Path to trained binary router (.pt file).
        features_file: Path to features .npy.
        labels_file: Path to binary labels .npy.
        thresholds: List of thresholds to evaluate.
        exp_dir: Experiment directory for saving results.

    Returns:
        Dict with per-threshold metrics and best threshold.
    """
    import torch
    from sklearn.metrics import classification_report, accuracy_score, f1_score

    if thresholds is None:
        thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

    # Load model
    router = AdaptiveRouter()
    router.load(model_path)

    # Load data
    features = np.load(features_file)
    labels = np.load(labels_file)

    # Split same way as training (use same seed)
    from sklearn.model_selection import train_test_split
    _, X_val, _, y_val = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Get probabilities for validation set
    X_tensor = torch.FloatTensor(X_val).to(router.device)
    router.model.eval()
    with torch.no_grad():
        logits = router.model(X_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()

    # p(GRAPH_NEEDED) = probs[:, 1]
    p_graph = probs[:, 1]

    results = []
    for t in thresholds:
        preds = (p_graph >= t).astype(int)
        acc = accuracy_score(y_val, preds)
        macro_f1 = f1_score(y_val, preds, average="macro")
        per_class = f1_score(y_val, preds, average=None)
        graph_pct = preds.mean()

        results.append({
            "threshold": t,
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
            "vec_suf_f1": float(per_class[0]) if len(per_class) > 0 else 0,
            "grp_nd_f1": float(per_class[1]) if len(per_class) > 1 else 0,
            "pct_routed_graph": float(graph_pct),
        })

    # Find best threshold by macro F1
    best = max(results, key=lambda r: r["macro_f1"])

    print(f"\n{'='*70}")
    print(f"  THRESHOLD SWEEP — Binary Router")
    print(f"{'='*70}")
    header = f"{'Threshold':>10} {'Accuracy':>9} {'Macro F1':>9} {'VecSuf F1':>10} {'GrpNd F1':>9} {'%Graph':>7}"
    print(header)
    print("-" * len(header))
    for r in results:
        marker = " <-- best" if r["threshold"] == best["threshold"] else ""
        print(f"{r['threshold']:>10.2f} {r['accuracy']:>9.4f} {r['macro_f1']:>9.4f} "
              f"{r['vec_suf_f1']:>10.4f} {r['grp_nd_f1']:>9.4f} {r['pct_routed_graph']:>7.1%}{marker}")

    output = {
        "thresholds": results,
        "best_threshold": best["threshold"],
        "best_macro_f1": best["macro_f1"],
    }

    if exp_dir:
        import json
        save_dir = EXPERIMENTS_DIR / exp_dir
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / "threshold_sweep.json"
        with open(save_path, 'w') as f:
            json.dump(output, f, indent=2)
        print(f"\nThreshold sweep saved to: {save_path}")

    return output


def compare_experiments(exp_dir: str):
    """
    Read all results_*.json files from exp_dir and print a comparison table.
    Works with both sklearn (results_RandomForest.json etc.) and MLP results.
    """
    base_dir = EXPERIMENTS_DIR / exp_dir
    label_names = ["VECTOR", "GRAPH", "HYBRID"]

    print(f"\n{'='*80}")
    print(f"  CLASSIFIER COMPARISON — experiments/{exp_dir}")
    print(f"{'='*80}")

    # Collect all result files
    rows = []

    # sklearn individual results: results_<Name>.json
    for p in sorted(base_dir.glob("results_*.json")):
        with open(p) as f:
            data = json.load(f)
        method = data.get("method", p.stem.replace("results_", ""))
        per_class = data.get("val_per_class", {})
        # Detect binary vs 3-class from per_class keys
        is_binary_sklearn = "VECTOR_SUFFICIENT" in per_class
        row = {
            "method": method,
            "val_acc": data.get("val_accuracy", 0),
            "val_macro_f1": data.get("val_macro_f1", 0),
            "train_acc": data.get("train_accuracy", 0),
        }
        if is_binary_sklearn:
            row["vec_suf_f1"] = per_class.get("VECTOR_SUFFICIENT", {}).get("f1", 0)
            row["grp_nd_f1"] = per_class.get("GRAPH_NEEDED", {}).get("f1", 0)
            row["vector_f1"] = row["vec_suf_f1"]
            row["graph_f1"] = row["grp_nd_f1"]
            row["hybrid_f1"] = 0
        else:
            row["vector_f1"] = per_class.get("VECTOR", {}).get("f1", 0)
            row["graph_f1"] = per_class.get("GRAPH", {}).get("f1", 0)
            row["hybrid_f1"] = per_class.get("HYBRID", {}).get("f1", 0)
        rows.append(row)

    # MLP results: training_results*.json (one per variant)
    for mlp_path in sorted(base_dir.glob("training_results*.json")):
        with open(mlp_path) as f:
            data = json.load(f)
        val_report = data.get("val_classification_report", {})
        cfg = data.get("training_config", {})

        # Build descriptive method name from config
        tags = []
        if cfg.get("use_smote"):
            tags.append("SMOTE")
        if cfg.get("use_focal_loss"):
            tags.append("Focal")
        if cfg.get("balance"):
            tags.append("balanced")
        if cfg.get("oversample"):
            tags.append("oversample")
        variant = "+".join(tags) if tags else "standard"
        n_classes = cfg.get("num_classes", 3)
        prefix = "MLP" if n_classes == 3 else "MLP-Binary"
        method_name = f"{prefix} ({variant})"

        row = {
            "method": method_name,
            "val_acc": data.get("best_val_acc", 0),
            "val_macro_f1": val_report.get("macro avg", {}).get("f1-score", 0),
            "train_acc": data.get("train_classification_report", {}).get("accuracy", 0),
        }
        if n_classes == 2:
            row["vec_suf_f1"] = val_report.get("VECTOR_SUFFICIENT", {}).get("f1-score", 0)
            row["grp_nd_f1"] = val_report.get("GRAPH_NEEDED", {}).get("f1-score", 0)
            row["vector_f1"] = row["vec_suf_f1"]
            row["graph_f1"] = row["grp_nd_f1"]
            row["hybrid_f1"] = 0
        else:
            row["vector_f1"] = val_report.get("VECTOR", {}).get("f1-score", 0)
            row["graph_f1"] = val_report.get("GRAPH", {}).get("f1-score", 0)
            row["hybrid_f1"] = val_report.get("HYBRID", {}).get("f1-score", 0)
        rows.append(row)

    if not rows:
        print("No results found. Run --sklearn or --train first.")
        return

    # Sort by macro F1 descending
    rows.sort(key=lambda r: r["val_macro_f1"], reverse=True)

    # Detect if any binary results are present
    has_binary = any("Binary" in r.get("method", "") or r.get("vec_suf_f1", 0) > 0 for r in rows)

    # Print table
    if has_binary:
        header = f"{'Method':<30} {'Val Acc':>8} {'Macro F1':>9} {'Train Acc':>10} {'VecSuf F1':>9} {'GrpNd F1':>9}"
    else:
        header = f"{'Method':<30} {'Val Acc':>8} {'Macro F1':>9} {'Train Acc':>10} {'Vec F1':>7} {'Grp F1':>7} {'Hyb F1':>7}"
    print(f"\n{header}")
    print("-" * len(header))
    for r in rows:
        if has_binary:
            print(f"{r['method']:<30} {r['val_acc']:>8.4f} {r['val_macro_f1']:>9.4f} {r['train_acc']:>10.4f} "
                  f"{r.get('vec_suf_f1', r.get('vector_f1', 0)):>9.3f} {r.get('grp_nd_f1', r.get('graph_f1', 0)):>9.3f}")
        else:
            print(f"{r['method']:<30} {r['val_acc']:>8.4f} {r['val_macro_f1']:>9.4f} {r['train_acc']:>10.4f} "
                  f"{r['vector_f1']:>7.3f} {r['graph_f1']:>7.3f} {r['hybrid_f1']:>7.3f}")

    print(f"\n{'='*80}")
    best = rows[0]
    print(f"  Best: {best['method']} (Macro F1 = {best['val_macro_f1']:.4f})")
    print(f"{'='*80}\n")

    # Save comparison
    comparison_path = base_dir / "comparison.json"
    with open(comparison_path, 'w') as f:
        json.dump({"ranked_methods": rows}, f, indent=2)
    print(f"Comparison saved to: {comparison_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train or test router")
    parser.add_argument("--train", action="store_true", help="Train MLP router")
    parser.add_argument("--sklearn", action="store_true", help="Train sklearn classifiers (LR, SVC, RF, GBT)")
    parser.add_argument("--compare", action="store_true", help="Compare all trained classifiers")
    parser.add_argument("--test", type=str, help="Test query")
    parser.add_argument("--model", type=str, default="router_model.pt", help="Model file")
    parser.add_argument("--exp-dir", type=str, default=None, help="Experiment subdirectory under experiments/ (e.g. '5k')")
    parser.add_argument("--balance", action="store_true", help="Downsample majority classes to match smallest class count")
    parser.add_argument("--oversample", action="store_true", help="Oversample minority classes to match largest class count")
    parser.add_argument("--smote", action="store_true", help="Use SMOTE for synthetic minority oversampling")
    parser.add_argument("--focal-loss", action="store_true", help="Use Focal Loss instead of CrossEntropyLoss")
    parser.add_argument("--focal-gamma", type=float, default=2.0, help="Gamma for focal loss")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--num-classes", type=int, default=NUM_CLASSES, help="Number of output classes")
    parser.add_argument("--dropout", type=float, default=0.4, help="Dropout rate")

    args = parser.parse_args()

    if args.compare:
        exp_dir = args.exp_dir or "5k"
        compare_experiments(exp_dir)
    elif args.sklearn:
        exp_dir = args.exp_dir
        features_file = "router_training_features.npy"
        labels_file = "router_training_labels.npy"
        if exp_dir:
            features_file = str(EXPERIMENTS_DIR / exp_dir / features_file)
            labels_file = str(EXPERIMENTS_DIR / exp_dir / labels_file)
        router = train_sklearn_router(
            exp_dir=exp_dir,
            features_file=features_file,
            labels_file=labels_file,
        )
        # Auto-compare after training
        compare_experiments(exp_dir or "checkpoints")
    elif args.train:
        exp_dir = args.exp_dir
        features_file = "router_training_features.npy"
        labels_file = "router_binary_labels.npy" if args.num_classes == 2 else "router_training_labels.npy"
        if exp_dir:
            features_file = str(EXPERIMENTS_DIR / exp_dir / features_file)
            labels_file = str(EXPERIMENTS_DIR / exp_dir / labels_file)
        router = train_router(model_name=args.model, exp_dir=exp_dir,
                              features_file=features_file, labels_file=labels_file,
                              balance=args.balance, oversample=args.oversample,
                              use_smote=args.smote, use_focal_loss=args.focal_loss,
                              focal_gamma=args.focal_gamma, seed=args.seed,
                              num_classes=args.num_classes, dropout=args.dropout)
    elif args.test:
        model_path = EXPERIMENTS_DIR / "checkpoints" / args.model
        router = AdaptiveRouter(str(model_path))
        decision, probs = router.route(args.test)
        print(f"\nQuery: {args.test}")
        print(f"Decision: {decision}")
        print(f"Probabilities: VECTOR={probs[0]:.3f}, GRAPH={probs[1]:.3f}, HYBRID={probs[2]:.3f}")
    else:
        print("Use --train for MLP, --sklearn for tree classifiers, --compare to compare, or --test 'query'")
