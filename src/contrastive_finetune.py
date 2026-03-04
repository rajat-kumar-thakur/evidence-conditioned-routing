"""
Contrastive fine-tuning of the router embedding model.

Fine-tunes all-MiniLM-L6-v2 with BatchHardTripletLoss so that
VECTOR_SUFFICIENT and GRAPH_NEEDED queries form distinct clusters.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset as HFDataset
from sentence_transformers import SentenceTransformer, losses, evaluation
from sentence_transformers.trainer import SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments

from .config import (
    ROUTER_EMBEDDING_MODEL, EXPERIMENTS_DIR, PROCESSED_DATA_DIR,
)


def make_hf_dataset(queries, labels):
    """Create HuggingFace Dataset for sentence-transformers Trainer."""
    return HFDataset.from_dict({
        "sentence": queries,
        "label": [int(l) for l in labels],
    })


def load_training_data(exp_dir: str):
    """Load queries and binary labels from experiment directory."""
    base = EXPERIMENTS_DIR / exp_dir

    # Load IDs
    ids_path = base / "router_training_ids.json"
    ids = json.load(open(ids_path))

    # Load binary labels
    labels_path = base / "router_training_binary_labels.npy"
    if not labels_path.exists():
        labels_path = base / "router_binary_labels.npy"
    labels = np.load(labels_path)

    # Recover queries from hotpotqa_5000.json
    samples_path = PROCESSED_DATA_DIR / "hotpotqa_5000.json"
    samples = json.load(open(samples_path, encoding="utf-8"))
    id_to_q = {s["id"]: s["question"] for s in samples}
    queries = [id_to_q[i] for i in ids]

    assert len(queries) == len(labels), f"{len(queries)} queries vs {len(labels)} labels"
    return queries, labels


def train_contrastive(
    exp_dir: str = "5k_v2",
    output_dir: str = None,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 2e-5,
    margin: float = 0.5,
    loss_type: str = "batch_hard_triplet",
    seed: int = 42,
):
    """
    Fine-tune sentence transformer with contrastive loss.

    Args:
        exp_dir: Source experiment with labels.
        output_dir: Where to save fine-tuned model.
        epochs: Training epochs.
        batch_size: Batch size (larger = more hard negatives).
        lr: Learning rate.
        margin: Triplet margin.
        loss_type: One of batch_hard_triplet, batch_all_triplet, online_contrastive.
        seed: Random seed.
    """
    if output_dir is None:
        output_dir = str(EXPERIMENTS_DIR / f"{exp_dir}_contrastive" / "finetuned_model")
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading training data from {exp_dir}...")
    queries, labels = load_training_data(exp_dir)
    print(f"  {len(queries)} queries, {(labels==0).sum()} VECTOR, {(labels==1).sum()} GRAPH")

    # Train/val split (stratified)
    from sklearn.model_selection import train_test_split
    train_q, val_q, train_l, val_l = train_test_split(
        queries, labels, test_size=0.2, stratify=labels, random_state=seed
    )
    print(f"  Train: {len(train_q)}, Val: {len(val_q)}")

    # Load base model
    print(f"\nLoading base model: {ROUTER_EMBEDDING_MODEL}")
    model = SentenceTransformer(ROUTER_EMBEDDING_MODEL)

    # Create dataset
    train_dataset = make_hf_dataset(train_q, train_l)

    # Select loss
    if loss_type == "batch_hard_triplet":
        loss = losses.BatchHardTripletLoss(
            model=model,
            margin=margin,
            distance_metric=losses.BatchHardTripletLossDistanceFunction.cosine_distance,
        )
    elif loss_type == "batch_all_triplet":
        loss = losses.BatchAllTripletLoss(
            model=model,
            margin=margin,
            distance_metric=losses.BatchHardTripletLossDistanceFunction.cosine_distance,
        )
    elif loss_type == "batch_semi_hard":
        loss = losses.BatchSemiHardTripletLoss(
            model=model,
            margin=margin,
            distance_metric=losses.BatchHardTripletLossDistanceFunction.cosine_distance,
        )
    elif loss_type == "softmax":
        loss = losses.SoftmaxLoss(
            model=model,
            sentence_embedding_dimension=model.get_sentence_embedding_dimension(),
            num_labels=2,
        )
    else:
        raise ValueError(f"Unknown loss: {loss_type}")
    print(f"Loss: {loss_type} (margin={margin})")

    # Training args
    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(out_path / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=lr,
        warmup_steps=50,
        seed=seed,
        logging_steps=50,
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=False,
        report_to="none",
    )

    # Trainer
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        loss=loss,
    )

    print(f"\nStarting contrastive fine-tuning ({epochs} epochs, bs={batch_size}, lr={lr})...")
    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0
    print(f"Training complete in {elapsed:.1f}s")

    # Save final model
    final_path = out_path / "final"
    model.save(str(final_path))
    print(f"Model saved to {final_path}")

    # Evaluate: compute silhouette score before/after
    print("\nEvaluating embedding quality...")
    base_model = SentenceTransformer(ROUTER_EMBEDDING_MODEL)

    base_embs = base_model.encode(val_q, show_progress_bar=False, batch_size=64)
    ft_embs = model.encode(val_q, show_progress_bar=False, batch_size=64)

    from sklearn.metrics import silhouette_score
    from sklearn.metrics.pairwise import cosine_similarity

    base_sil = silhouette_score(base_embs, val_l, metric="cosine")
    ft_sil = silhouette_score(ft_embs, val_l, metric="cosine")

    # Centroid similarity
    def centroid_sim(embs, labels):
        c0 = embs[labels == 0].mean(axis=0)
        c1 = embs[labels == 1].mean(axis=0)
        return float(cosine_similarity(c0.reshape(1, -1), c1.reshape(1, -1))[0, 0])

    base_csim = centroid_sim(base_embs, val_l)
    ft_csim = centroid_sim(ft_embs, val_l)

    print(f"\n{'Metric':<30} {'Before':>10} {'After':>10} {'Delta':>10}")
    print("-" * 65)
    print(f"{'Silhouette Score':<30} {base_sil:>10.4f} {ft_sil:>10.4f} {ft_sil-base_sil:>+10.4f}")
    print(f"{'Centroid Cosine Similarity':<30} {base_csim:>10.4f} {ft_csim:>10.4f} {ft_csim-base_csim:>+10.4f}")

    # Save eval results
    eval_results = {
        "exp_dir": exp_dir,
        "loss_type": loss_type,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "margin": margin,
        "train_samples": len(train_q),
        "val_samples": len(val_q),
        "training_time_s": round(elapsed, 1),
        "before": {
            "silhouette_score": round(base_sil, 6),
            "centroid_cosine_sim": round(base_csim, 6),
        },
        "after": {
            "silhouette_score": round(ft_sil, 6),
            "centroid_cosine_sim": round(ft_csim, 6),
        },
        "model_path": str(final_path),
    }

    eval_path = out_path / "contrastive_eval.json"
    with open(eval_path, "w") as f:
        json.dump(eval_results, f, indent=2)
    print(f"\nEvaluation saved to {eval_path}")

    return model, eval_results


def extract_and_train(
    contrastive_model_path: str,
    source_exp_dir: str = "5k_v2",
    target_exp_dir: str = None,
):
    """
    Re-extract features using fine-tuned model and train router.

    Args:
        contrastive_model_path: Path to fine-tuned sentence transformer.
        source_exp_dir: Source experiment with labels/IDs.
        target_exp_dir: Target experiment directory for new features.
    """
    if target_exp_dir is None:
        target_exp_dir = f"{source_exp_dir}_contrastive"

    target_base = EXPERIMENTS_DIR / target_exp_dir
    target_base.mkdir(parents=True, exist_ok=True)

    # Load queries
    queries, _ = load_training_data(source_exp_dir)

    # Load fine-tuned model
    print(f"Loading fine-tuned model from {contrastive_model_path}")
    ft_model = SentenceTransformer(contrastive_model_path)
    embed_dim = ft_model.get_sentence_embedding_dimension()
    print(f"  Embedding dim: {embed_dim}")

    # Extract fine-tuned embeddings
    print("Extracting fine-tuned embeddings...")
    ft_embeddings = ft_model.encode(
        queries, show_progress_bar=True, batch_size=32, convert_to_numpy=True
    )
    print(f"  Embeddings: {ft_embeddings.shape}")

    # Get non-embedding features from source experiment
    source_features = np.load(str(EXPERIMENTS_DIR / source_exp_dir / "router_training_features.npy"))
    # Source is 411d = 384 embedding + 27 extra
    non_embed = source_features[:, 384:]  # 27d
    print(f"  Non-embedding features: {non_embed.shape}")

    # Combine
    new_features = np.concatenate([ft_embeddings, non_embed], axis=1)
    print(f"  Combined features: {new_features.shape}")

    # Save
    np.save(str(target_base / "router_training_features.npy"), new_features)

    # Copy labels and IDs
    for fname in ["router_training_labels.npy", "router_training_binary_labels.npy",
                   "router_binary_labels.npy", "router_training_ids.json"]:
        src = EXPERIMENTS_DIR / source_exp_dir / fname
        if src.exists():
            import shutil
            shutil.copy2(str(src), str(target_base / fname))

    print(f"\nSaved to {target_base}/")
    print(f"  Features: {new_features.shape}")
    print(f"\nNow train with:")
    print(f"  python -m src.router --train --exp-dir {target_exp_dir} --num-classes 2 --smote --focal-loss")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Contrastive fine-tuning for router embeddings")
    sub = parser.add_subparsers(dest="command")

    # train
    p = sub.add_parser("train", help="Fine-tune embedding model")
    p.add_argument("--exp-dir", type=str, default="5k_v2")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--margin", type=float, default=0.5)
    p.add_argument("--loss", type=str, default="batch_hard_triplet",
                    choices=["batch_hard_triplet", "batch_all_triplet",
                             "batch_semi_hard", "softmax"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default=None,
                    help="Custom output directory for fine-tuned model")

    # extract
    p = sub.add_parser("extract", help="Extract features with fine-tuned model and prepare for training")
    p.add_argument("--model-path", type=str, required=True)
    p.add_argument("--source-exp-dir", type=str, default="5k_v2")
    p.add_argument("--target-exp-dir", type=str, default=None)

    args = parser.parse_args()

    if args.command == "train":
        model, results = train_contrastive(
            exp_dir=args.exp_dir,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            margin=args.margin,
            loss_type=args.loss,
            seed=args.seed,
        )
    elif args.command == "extract":
        extract_and_train(
            contrastive_model_path=args.model_path,
            source_exp_dir=args.source_exp_dir,
            target_exp_dir=args.target_exp_dir,
        )
    else:
        parser.print_help()
