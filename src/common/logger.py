"""Logging configuration for the research project."""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

from rich.console import Console
from rich.logging import RichHandler


# Global console for rich output
console = Console()


def setup_logging(
    level: str = "INFO",
    log_file: Optional[Path] = None,
    experiment_name: Optional[str] = None,
) -> logging.Logger:
    """
    Set up logging configuration for the project.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional path to log file
        experiment_name: Optional experiment name for log file naming

    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger("rag_research")
    logger.setLevel(getattr(logging, level.upper()))

    # Clear existing handlers
    logger.handlers.clear()

    # Console handler with Rich formatting
    console_handler = RichHandler(
        console=console,
        show_time=True,
        show_path=False,
        rich_tracebacks=True,
        tracebacks_show_locals=True,
    )
    console_handler.setLevel(getattr(logging, level.upper()))
    console_format = logging.Formatter("%(message)s")
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # File handler if specified
    if log_file or experiment_name:
        if log_file is None:
            from src.common.config import PROJECT_ROOT

            logs_dir = PROJECT_ROOT / "experiments" / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            exp_name = experiment_name or "experiment"
            log_file = logs_dir / f"{exp_name}_{timestamp}.log"

        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)  # Log everything to file
        file_format = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d | %(message)s"
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Get a logger instance.

    Args:
        name: Optional name for the logger (will be appended to 'rag_research')

    Returns:
        Logger instance
    """
    if name:
        return logging.getLogger(f"rag_research.{name}")
    return logging.getLogger("rag_research")


class ExperimentLogger:
    """
    Logger for tracking experiment metrics and results.

    Provides structured logging for experiments with optional
    integration with Weights & Biases and MLflow.
    """

    def __init__(
        self,
        experiment_name: str,
        use_wandb: bool = False,
        use_mlflow: bool = False,
        config: Optional[dict] = None,
    ):
        self.experiment_name = experiment_name
        self.logger = get_logger(experiment_name)
        self.metrics: dict = {}
        self.use_wandb = use_wandb
        self.use_mlflow = use_mlflow

        if use_wandb:
            import wandb

            wandb.init(
                project="graphrag-vs-vectorrag",
                name=experiment_name,
                config=config or {},
            )
            self.wandb = wandb

        if use_mlflow:
            import mlflow

            mlflow.set_experiment(experiment_name)
            self.mlflow_run = mlflow.start_run()
            if config:
                mlflow.log_params(config)

    def log_metric(self, name: str, value: float, step: Optional[int] = None):
        """Log a metric value."""
        self.metrics[name] = value
        self.logger.info(f"Metric: {name} = {value}")

        if self.use_wandb:
            self.wandb.log({name: value}, step=step)

        if self.use_mlflow:
            import mlflow

            mlflow.log_metric(name, value, step=step)

    def log_metrics(self, metrics: dict, step: Optional[int] = None):
        """Log multiple metrics at once."""
        for name, value in metrics.items():
            self.log_metric(name, value, step)

    def log_artifact(self, artifact_path: Path, artifact_type: str = "file"):
        """Log an artifact (file or directory)."""
        self.logger.info(f"Artifact logged: {artifact_path}")

        if self.use_wandb:
            self.wandb.save(str(artifact_path))

        if self.use_mlflow:
            import mlflow

            if artifact_path.is_dir():
                mlflow.log_artifacts(str(artifact_path))
            else:
                mlflow.log_artifact(str(artifact_path))

    def finish(self):
        """Finish the experiment logging session."""
        self.logger.info(f"Experiment '{self.experiment_name}' completed")
        self.logger.info(f"Final metrics: {self.metrics}")

        if self.use_wandb:
            self.wandb.finish()

        if self.use_mlflow:
            import mlflow

            mlflow.end_run()
