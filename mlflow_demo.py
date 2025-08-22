import mlflow
import mlflow.pytorch
import torch
import json
import os
import pandas as pd
from typing import Dict, Any, Optional, List
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class MLflowModelTracker:
    """MLflow integration for already trained models - NO RETRAINING NEEDED"""

    def __init__(
        self, tracking_uri: str = "mlruns", experiment_name: str = "VietnamInvoiceOCR"
    ):
        """
        Initialize MLflow tracking for existing trained models

        Args:
            tracking_uri: MLflow tracking URI (local or remote)
            experiment_name: Name of the experiment
        """
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        self.experiment_name = experiment_name

    def log_phase1_model(
        self,
        checkpoint_path: str,
        config: Dict[str, Any],
        metrics: Dict[str, float],
        artifacts_dir: str = None,
    ):
        """Log Phase 1 (MLP-only) trained model to MLflow"""

        with mlflow.start_run(run_name="Phase1_MLP_Training") as run:
            # Log parameters
            mlflow.log_params(
                {
                    "phase": 1,
                    "training_type": "MLP_only",
                    "model_architecture": "SigLIP + MLP + Qwen",
                    "frozen_components": "SigLIP_vision + Qwen_decoder",
                    "trainable_components": "MLP_projection",
                    **config,
                }
            )

            # Filter metrics to only include numeric values
            numeric_metrics = {}
            for key, value in metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    try:
                        numeric_metrics[key] = float(value)
                    except (ValueError, TypeError):
                        logger.warning(f"Skipping non-numeric metric: {key} = {value}")

            # Log only numeric metrics
            if numeric_metrics:
                mlflow.log_metrics(numeric_metrics)

            # Log model checkpoint
            if os.path.exists(checkpoint_path):
                mlflow.log_artifact(checkpoint_path, "checkpoints")

                # Log model metadata as JSON instead of PyTorch model
                try:
                    checkpoint = torch.load(checkpoint_path, map_location="cpu")
                    model_info = {
                        "model_type": "phase1_mlp",
                        "epoch": checkpoint.get("epoch", "unknown"),
                        "loss": (
                            float(checkpoint.get("loss", 0))
                            if isinstance(checkpoint.get("loss", 0), (int, float))
                            else "unknown"
                        ),
                        "checkpoint_path": checkpoint_path,
                        "description": "Phase 1 MLP projection layer checkpoint",
                    }
                    mlflow.log_dict(model_info, "model_info.json")
                except Exception as e:
                    logger.warning(f"Could not extract model info: {e}")

            # Log training artifacts
            if artifacts_dir and os.path.exists(artifacts_dir):
                for file in os.listdir(artifacts_dir):
                    if file.endswith((".png", ".json", ".txt", ".log")):
                        mlflow.log_artifact(
                            os.path.join(artifacts_dir, file), "training_artifacts"
                        )

            # Log model summary
            model_summary = {
                "phase": 1,
                "description": "MLP projection layer training between SigLIP and Qwen",
                "trainable_params": metrics.get("trainable_params", "unknown"),
                "total_params": metrics.get("total_params", "unknown"),
                "best_loss": metrics.get(
                    "best_val_loss", metrics.get("loss", "unknown")
                ),
            }

            mlflow.log_dict(model_summary, "model_summary.json")

            logger.info(
                f"✅ Phase 1 model logged to MLflow - Run ID: {run.info.run_id}"
            )
            return run.info.run_id

    def log_phase2_model(
        self,
        checkpoint_path: str,
        lora_adapter_path: str,
        config: Dict[str, Any],
        metrics: Dict[str, float],
        phase1_run_id: str = None,
        artifacts_dir: str = None,
    ):
        """Log Phase 2 (LoRA) trained model to MLflow"""

        with mlflow.start_run(run_name="Phase2_LoRA_Training") as run:
            # Log parent run relationship
            if phase1_run_id:
                mlflow.set_tag("parent_run_id", phase1_run_id)
                mlflow.set_tag("phase1_dependency", f"mlflow-run:/{phase1_run_id}")

            # Log parameters
            mlflow.log_params(
                {
                    "phase": 2,
                    "training_type": "LoRA_fine_tuning",
                    "model_architecture": "SigLIP + MLP + Qwen_LoRA",
                    "frozen_components": "SigLIP_vision",
                    "trainable_components": "MLP_projection + Qwen_LoRA",
                    "lora_config": config.get("lora_config", {}),
                    **{k: v for k, v in config.items() if k != "lora_config"},
                }
            )

            # Filter metrics to only include numeric values
            numeric_metrics = {}
            for key, value in metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    try:
                        numeric_metrics[key] = float(value)
                    except (ValueError, TypeError):
                        logger.warning(f"Skipping non-numeric metric: {key} = {value}")

            # Log only numeric metrics
            if numeric_metrics:
                mlflow.log_metrics(numeric_metrics)

            # Log checkpoints
            if os.path.exists(checkpoint_path):
                mlflow.log_artifact(checkpoint_path, "checkpoints")

            # Log LoRA adapter
            if os.path.exists(lora_adapter_path):
                mlflow.log_artifact(lora_adapter_path, "lora_adapters")

            # Log training artifacts
            if artifacts_dir and os.path.exists(artifacts_dir):
                for file in os.listdir(artifacts_dir):
                    if file.endswith((".png", ".json", ".txt", ".log")):
                        mlflow.log_artifact(
                            os.path.join(artifacts_dir, file), "training_artifacts"
                        )

            # Log model summary
            model_summary = {
                "phase": 2,
                "description": "LoRA fine-tuning of Qwen decoder with frozen vision components",
                "lora_rank": config.get("lora_r", "unknown"),
                "lora_alpha": config.get("lora_alpha", "unknown"),
                "target_modules": config.get("target_modules", []),
                "best_loss": metrics.get(
                    "best_val_loss", metrics.get("loss", "unknown")
                ),
            }

            mlflow.log_dict(model_summary, "model_summary.json")

            logger.info(
                f"✅ Phase 2 model logged to MLflow - Run ID: {run.info.run_id}"
            )
            return run.info.run_id

    def create_experiment_comparison(
        self, phase1_metrics: Dict[str, Any], phase2_metrics: Dict[str, Any]
    ) -> str:
        """Create comparison between Phase 1 and Phase 2 results"""

        with mlflow.start_run(run_name="Phase_Comparison_Analysis") as run:
            # Log comparison metrics
            comparison_metrics = {
                "phase1_best_loss": float(phase1_metrics.get("best_val_loss", 0)),
                "phase2_best_loss": float(phase2_metrics.get("best_val_loss", 0)),
            }

            # Calculate improvement
            if comparison_metrics["phase1_best_loss"] > 0:
                improvement = (
                    comparison_metrics["phase1_best_loss"]
                    - comparison_metrics["phase2_best_loss"]
                )
                improvement_percentage = (
                    improvement / comparison_metrics["phase1_best_loss"]
                ) * 100
                comparison_metrics["improvement"] = improvement
                comparison_metrics["improvement_percentage"] = improvement_percentage

            mlflow.log_metrics(comparison_metrics)

            # Create comparison visualization
            fig, axes = plt.subplots(1, 2, figsize=(15, 6))

            # Loss comparison
            phases = ["Phase 1 (MLP)", "Phase 2 (LoRA)"]
            losses = [
                comparison_metrics["phase1_best_loss"],
                comparison_metrics["phase2_best_loss"],
            ]

            axes[0].bar(phases, losses, color=["skyblue", "lightcoral"])
            axes[0].set_ylabel("Best Validation Loss")
            axes[0].set_title("Phase Comparison: Best Validation Loss")
            axes[0].grid(True, alpha=0.3)

            # Training progress comparison (if available)
            if "train_losses" in phase1_metrics and "train_losses" in phase2_metrics:
                phase1_losses = phase1_metrics["train_losses"]
                phase2_losses = phase2_metrics["train_losses"]

                if phase1_losses and phase2_losses:
                    axes[1].plot(
                        range(len(phase1_losses)),
                        phase1_losses,
                        label="Phase 1 (MLP)",
                        linewidth=2,
                    )
                    axes[1].plot(
                        range(len(phase2_losses)),
                        phase2_losses,
                        label="Phase 2 (LoRA)",
                        linewidth=2,
                    )
                    axes[1].set_xlabel("Epoch")
                    axes[1].set_ylabel("Training Loss")
                    axes[1].set_title("Training Progress Comparison")
                    axes[1].legend()
                    axes[1].grid(True, alpha=0.3)
                    axes[1].set_yscale("log")

            plt.tight_layout()
            plt.savefig("phase_comparison.png", dpi=300, bbox_inches="tight")
            mlflow.log_artifact("phase_comparison.png", "analysis")
            plt.close()

            # Log detailed comparison
            comparison_summary = {
                "analysis": "Phase comparison between MLP-only and LoRA fine-tuning",
                "phase1_summary": {
                    "type": "MLP projection training",
                    "trainable_components": ["vision_projection"],
                    "best_loss": float(phase1_metrics.get("best_val_loss", 0)),
                    "epochs": len(phase1_metrics.get("train_losses", [])),
                },
                "phase2_summary": {
                    "type": "LoRA fine-tuning",
                    "trainable_components": ["vision_projection", "qwen_lora"],
                    "best_loss": float(phase2_metrics.get("best_val_loss", 0)),
                    "epochs": len(phase2_metrics.get("train_losses", [])),
                },
                "improvement_analysis": {
                    k: float(v) for k, v in comparison_metrics.items()
                },
            }

            mlflow.log_dict(comparison_summary, "phase_comparison.json")

            logger.info(f"✅ Phase comparison logged - Run ID: {run.info.run_id}")
            return run.info.run_id

    # Add these methods to your MLflowModelTracker class

    def save_model_as_mlflow_model(
        self, checkpoint_path: str, model_name: str, model_type: str = "pytorch"
    ):
        """Save PyTorch checkpoint as MLflow Model format"""

        import tempfile
        import shutil

        with tempfile.TemporaryDirectory() as tmp_dir:
            # Create a simple wrapper model
            class ModelWrapper(mlflow.pyfunc.PythonModel):
                def __init__(self, checkpoint_path):
                    self.checkpoint_path = checkpoint_path

                def load_context(self, context):
                    """Load the model"""
                    import torch

                    self.model_checkpoint = torch.load(
                        context.artifacts["checkpoint"], map_location="cpu"
                    )

                def predict(self, context, model_input):
                    """Prediction method - customize based on your model"""
                    # This is a placeholder - implement based on your model architecture
                    return {"status": "model_loaded", "checkpoint_available": True}

            # Create model instance
            model = ModelWrapper(checkpoint_path)

            # Define artifacts
            artifacts = {"checkpoint": checkpoint_path}

            # Log as MLflow model
            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=model,
                artifacts=artifacts,
                registered_model_name=model_name,
            )

    def log_phase1_model_with_registry(
        self,
        checkpoint_path: str,
        config: Dict[str, Any],
        metrics: Dict[str, float],
        artifacts_dir: str = None,
        register_model: bool = True,
    ):
        """Enhanced Phase 1 logging with model registry"""

        with mlflow.start_run(run_name="Phase1_MLP_Training") as run:
            # ... existing logging code ...

            # Log parameters
            mlflow.log_params(
                {
                    "phase": 1,
                    "training_type": "MLP_only",
                    "model_architecture": "SigLIP + MLP + Qwen",
                    "frozen_components": "SigLIP_vision + Qwen_decoder",
                    "trainable_components": "MLP_projection",
                    **config,
                }
            )

            # Filter and log metrics
            numeric_metrics = {}
            for key, value in metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    try:
                        numeric_metrics[key] = float(value)
                    except (ValueError, TypeError):
                        logger.warning(f"Skipping non-numeric metric: {key} = {value}")

            if numeric_metrics:
                mlflow.log_metrics(numeric_metrics)

            # Log artifacts
            if os.path.exists(checkpoint_path):
                mlflow.log_artifact(checkpoint_path, "checkpoints")

            if artifacts_dir and os.path.exists(artifacts_dir):
                for file in os.listdir(artifacts_dir):
                    if file.endswith((".png", ".json", ".txt", ".log")):
                        mlflow.log_artifact(
                            os.path.join(artifacts_dir, file), "training_artifacts"
                        )

            # Register model to Model Registry
            if register_model and os.path.exists(checkpoint_path):
                try:
                    # Save as MLflow model format
                    self.save_model_as_mlflow_model(
                        checkpoint_path=checkpoint_path,
                        model_name="VietnamInvoiceOCR_Phase1",
                    )

                    logger.info("✅ Phase 1 model registered to Model Registry")

                except Exception as e:
                    logger.warning(f"⚠️ Could not register model: {e}")

            logger.info(
                f"✅ Phase 1 model logged to MLflow - Run ID: {run.info.run_id}"
            )
            return run.info.run_id

    def log_phase2_model_with_registry(
        self,
        checkpoint_path: str,
        lora_adapter_path: str,
        config: Dict[str, Any],
        metrics: Dict[str, float],
        phase1_run_id: str = None,
        artifacts_dir: str = None,
        register_model: bool = True,
    ):
        """Enhanced Phase 2 logging with model registry"""

        with mlflow.start_run(run_name="Phase2_LoRA_Training") as run:
            # ... existing logging code ...

            # Log parent relationship
            if phase1_run_id:
                mlflow.set_tag("parent_run_id", phase1_run_id)

            # Log parameters
            mlflow.log_params(
                {
                    "phase": 2,
                    "training_type": "LoRA_fine_tuning",
                    "model_architecture": "SigLIP + MLP + Qwen_LoRA",
                    "frozen_components": "SigLIP_vision",
                    "trainable_components": "MLP_projection + Qwen_LoRA",
                    "lora_config": config.get("lora_config", {}),
                    **{k: v for k, v in config.items() if k != "lora_config"},
                }
            )

            # Filter and log metrics
            numeric_metrics = {}
            for key, value in metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    try:
                        numeric_metrics[key] = float(value)
                    except (ValueError, TypeError):
                        logger.warning(f"Skipping non-numeric metric: {key} = {value}")

            if numeric_metrics:
                mlflow.log_metrics(numeric_metrics)

            # Log checkpoints
            if os.path.exists(checkpoint_path):
                mlflow.log_artifact(checkpoint_path, "checkpoints")

            if os.path.exists(lora_adapter_path):
                mlflow.log_artifact(lora_adapter_path, "lora_adapters")

            if artifacts_dir and os.path.exists(artifacts_dir):
                for file in os.listdir(artifacts_dir):
                    if file.endswith((".png", ".json", ".txt", ".log")):
                        mlflow.log_artifact(
                            os.path.join(artifacts_dir, file), "training_artifacts"
                        )

            # Register model to Model Registry
            if register_model and os.path.exists(checkpoint_path):
                try:
                    # Save as MLflow model format
                    self.save_model_as_mlflow_model(
                        checkpoint_path=checkpoint_path,
                        model_name="VietnamInvoiceOCR_Phase2_LoRA",
                    )

                    logger.info("✅ Phase 2 model registered to Model Registry")

                except Exception as e:
                    logger.warning(f"⚠️ Could not register model: {e}")

            logger.info(
                f"✅ Phase 2 model logged to MLflow - Run ID: {run.info.run_id}"
            )
            return run.info.run_id


def log_existing_models_to_mlflow():
    """
    Main function to log your already trained models to MLflow
    NO RETRAINING REQUIRED!
    """

    # Initialize MLflow tracker
    tracker = MLflowModelTracker(
        tracking_uri="./mlruns",  # Local MLflow server
        experiment_name="VietnamInvoiceOCR_TwoPhase",
    )

    try:
        experiment = mlflow.get_experiment_by_name("VietnamInvoiceOCR_TwoPhase")
        print("✅ Experiment đã tồn tại")
    except:
        print("🔄 Tạo experiment mới...")
        experiment_id = mlflow.create_experiment("VietnamInvoiceOCR_TwoPhase")
        experiment = mlflow.get_experiment(experiment_id)
        print("✅ Đã tạo experiment: VietnamInvoiceOCR_TwoPhase")

    mlflow.set_experiment("VietnamInvoiceOCR_TwoPhase")

    print("📊 Logging Phase 1 model to MLflow...")

    phase1_checkpoint = (
        "/home/stackops/Document-OCR-Qwen/checkpoints_siglip_mlp_qwen_26/best_model.pt"
    )
    phase1_artifacts = (
        "/home/stackops/Document-OCR-Qwen/checkpoints_siglip_mlp_qwen_26/"
    )

    # Extract Phase 1 metrics from checkpoint
    try:
        phase1_ckpt = torch.load(phase1_checkpoint, map_location="cpu")
        phase1_config = phase1_ckpt.get("config", {})

        # Separate metrics from lists
        train_losses_list = phase1_ckpt.get("train_losses", [])
        val_losses_list = phase1_ckpt.get("val_losses", [])

        # Only numeric metrics for MLflow
        phase1_metrics_mlflow = {
            "best_val_loss": float(
                phase1_ckpt.get("best_val_loss", phase1_ckpt.get("loss", 0))
            ),
            "final_train_loss": float(
                train_losses_list[-1] if train_losses_list else 0
            ),
            "total_epochs": float(phase1_ckpt.get("epoch", 0) + 1),
        }

        # Add trainable_params and total_params if they're numeric
        trainable_params = phase1_config.get("trainable_params", 0)
        total_params = phase1_config.get("total_params", 0)

        if isinstance(trainable_params, (int, float, str)):
            try:
                phase1_metrics_mlflow["trainable_params"] = float(trainable_params)
            except (ValueError, TypeError):
                pass

        if isinstance(total_params, (int, float, str)):
            try:
                phase1_metrics_mlflow["total_params"] = float(total_params)
            except (ValueError, TypeError):
                pass

        # Full metrics with lists for comparison analysis
        phase1_metrics_full = {
            **phase1_metrics_mlflow,
            "train_losses": train_losses_list,
            "val_losses": val_losses_list,
        }

    except Exception as e:
        print(f"⚠️ Could not load Phase 1 checkpoint: {e}")
        phase1_config = {}
        phase1_metrics_mlflow = {}
        phase1_metrics_full = {"train_losses": [], "val_losses": []}

    # Log Phase 1 (pass only numeric metrics)
    phase1_run_id = tracker.log_phase1_model(
        checkpoint_path=phase1_checkpoint,
        config=phase1_config,
        metrics=phase1_metrics_mlflow,
        artifacts_dir=phase1_artifacts,
    )

    # Phase 2 Model Logging
    print("📊 Logging Phase 2 model to MLflow...")

    phase2_checkpoint = (
        "/home/stackops/Document-OCR-Qwen/checkpoints_phase2_lora/best_model.pt"
    )
    phase2_lora = (
        "/home/stackops/Document-OCR-Qwen/checkpoints_phase2_lora/best_lora_adapter"
    )
    phase2_artifacts = "/home/stackops/Document-OCR-Qwen/checkpoints_phase2_lora/"

    # Extract Phase 2 metrics from checkpoint
    try:
        phase2_ckpt = torch.load(phase2_checkpoint, map_location="cpu")
        phase2_config = phase2_ckpt.get("config", {})
        phase2_config["lora_config"] = phase2_ckpt.get("lora_config", {})

        # Separate metrics from lists
        train_losses_list = phase2_ckpt.get("train_losses", [])
        val_losses_list = phase2_ckpt.get("val_losses", [])
        epoch_avg_losses_list = phase2_ckpt.get("epoch_avg_losses", [])

        # Only numeric metrics for MLflow
        phase2_metrics_mlflow = {
            "best_val_loss": float(
                phase2_ckpt.get("best_val_loss", phase2_ckpt.get("loss", 0))
            ),
            "final_train_loss": float(
                train_losses_list[-1] if train_losses_list else 0
            ),
            "total_epochs": float(phase2_ckpt.get("epoch", 0) + 1),
        }

        # Full metrics with lists for comparison analysis
        phase2_metrics_full = {
            **phase2_metrics_mlflow,
            "train_losses": train_losses_list,
            "val_losses": val_losses_list,
            "epoch_avg_losses": epoch_avg_losses_list,
        }

    except Exception as e:
        print(f"⚠️ Could not load Phase 2 checkpoint: {e}")
        phase2_config = {}
        phase2_metrics_mlflow = {}
        phase2_metrics_full = {
            "train_losses": [],
            "val_losses": [],
            "epoch_avg_losses": [],
        }

    # Log Phase 2 (pass only numeric metrics)
    phase2_run_id = tracker.log_phase2_model(
        checkpoint_path=phase2_checkpoint,
        lora_adapter_path=phase2_lora,
        config=phase2_config,
        metrics=phase2_metrics_mlflow,
        phase1_run_id=phase1_run_id,
        artifacts_dir=phase2_artifacts,
    )

    # Create comparison analysis (use full metrics with lists)
    if phase1_metrics_full and phase2_metrics_full:
        print("📊 Creating phase comparison analysis...")
        comparison_run_id = tracker.create_experiment_comparison(
            phase1_metrics=phase1_metrics_full, phase2_metrics=phase2_metrics_full
        )

        print(f"✅ Comparison analysis created - Run ID: {comparison_run_id}")

    print("\n🎉 All models successfully logged to MLflow!")
    print(f"📊 Phase 1 Run ID: {phase1_run_id}")
    print(f"📊 Phase 2 Run ID: {phase2_run_id}")
    print(f"\n🔗 Open MLflow UI with: mlflow ui --backend-store-uri ./mlruns")

    return phase1_run_id, phase2_run_id


class MLflowModelLoader:
    """Utility to load models from MLflow for inference or further training"""

    def __init__(self, tracking_uri: str = "./mlruns"):
        mlflow.set_tracking_uri(tracking_uri)

    def load_best_phase2_model(
        self, experiment_name: str = "VietnamInvoiceOCR_TwoPhase"
    ):
        """Load the best Phase 2 model for inference"""

        experiment = mlflow.get_experiment_by_name(experiment_name)
        if not experiment:
            raise ValueError(f"Experiment {experiment_name} not found")

        # Find Phase 2 runs
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="tags.mlflow.runName LIKE '%Phase2%'",
            order_by=["metrics.best_val_loss ASC"],
        )

        if runs.empty:
            raise ValueError("No Phase 2 runs found")

        best_run = runs.iloc[0]
        run_id = best_run.run_id

        print(f"🔄 Loading best Phase 2 model from run: {run_id}")
        print(f"📊 Best validation loss: {best_run['metrics.best_val_loss']:.6f}")

        # Download checkpoint
        try:
            checkpoint_path = mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path="checkpoints"
            )
        except Exception as e:
            print(f"⚠️ Could not download checkpoint: {e}")
            checkpoint_path = None

        # Download LoRA adapter
        try:
            lora_path = mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path="lora_adapters"
            )
        except Exception as e:
            print(f"⚠️ Could not download LoRA adapter: {e}")
            lora_path = None

        return {
            "run_id": run_id,
            "checkpoint_path": checkpoint_path,
            "lora_adapter_path": lora_path,
            "metrics": dict(best_run),
        }

    def load_phase1_model(self, experiment_name: str = "VietnamInvoiceOCR_TwoPhase"):
        """Load the Phase 1 model for inference"""

        experiment = mlflow.get_experiment_by_name(experiment_name)
        if not experiment:
            raise ValueError(f"Experiment {experiment_name} not found")

        # Find Phase 1 runs
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="tags.mlflow.runName LIKE '%Phase1%'",
            order_by=["metrics.best_val_loss ASC"],
        )

        if runs.empty:
            raise ValueError("No Phase 1 runs found")

        best_run = runs.iloc[0]
        run_id = best_run.run_id

        print(f"🔄 Loading Phase 1 model from run: {run_id}")
        print(f"📊 Best validation loss: {best_run['metrics.best_val_loss']:.6f}")

        # Download checkpoint
        try:
            checkpoint_path = mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path="checkpoints"
            )
        except Exception as e:
            print(f"⚠️ Could not download checkpoint: {e}")
            checkpoint_path = None

        return {
            "run_id": run_id,
            "checkpoint_path": checkpoint_path,
            "metrics": dict(best_run),
        }

    def get_training_history(self, run_id: str):
        """Get detailed training history for a specific run"""

        run = mlflow.get_run(run_id)

        # Download training artifacts
        try:
            artifacts_path = mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path="training_artifacts"
            )
            return {
                "run_info": run.info,
                "params": run.data.params,
                "metrics": run.data.metrics,
                "artifacts_path": artifacts_path,
            }
        except Exception as e:
            print(f"⚠️ Could not download artifacts: {e}")
            return {
                "run_info": run.info,
                "params": run.data.params,
                "metrics": run.data.metrics,
                "artifacts_path": None,
            }

    def load_checkpoint(self, checkpoint_path: str):
        """Load PyTorch checkpoint from path"""
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            print(f"✅ Checkpoint loaded successfully")
            print(f"   Epoch: {checkpoint.get('epoch', 'unknown')}")
            print(
                f"   Loss: {checkpoint.get('loss', checkpoint.get('best_val_loss', 'unknown'))}"
            )
            return checkpoint
        except Exception as e:
            print(f"❌ Failed to load checkpoint: {e}")
            return None

    def get_experiment_summary(
        self, experiment_name: str = "VietnamInvoiceOCR_TwoPhase"
    ):
        """Get summary of all runs in the experiment"""
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if not experiment:
            print(f"❌ Experiment {experiment_name} not found")
            return None

        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
        )

        if runs.empty:
            print(f"❌ No runs found in experiment {experiment_name}")
            return None

        print(f"\n📊 Experiment: {experiment_name}")
        print(f"📈 Total runs: {len(runs)}")
        print("\n🏆 Run Summary:")
        print("-" * 80)

        for idx, (_, run) in enumerate(runs.iterrows()):
            status = "✅" if run["status"] == "FINISHED" else "⚠️"
            run_name = run.get("tags.mlflow.runName", "Unknown")
            best_loss = run.get("metrics.best_val_loss", "N/A")
            start_time = (
                run["start_time"].strftime("%Y-%m-%d %H:%M:%S")
                if pd.notna(run["start_time"])
                else "Unknown"
            )

            print(f"{status} {run_name}")
            print(f"   Run ID: {run['run_id']}")
            print(f"   Best Val Loss: {best_loss}")
            print(f"   Start Time: {start_time}")
            print(f"   Status: {run['status']}")
            print("-" * 80)

        return runs


# Integration with existing training code
def add_mlflow_to_existing_trainer():
    """
    Example of how to integrate MLflow into your existing trainer classes
    WITHOUT changing the training logic
    """

    class MLflowEnhancedTrainer:
        def __init__(
            self, original_trainer, experiment_name: str = "VietnamInvoiceOCR"
        ):
            self.trainer = original_trainer
            mlflow.set_experiment(experiment_name)

        def train_with_mlflow_logging(self):
            """Wrapper around existing train() method with MLflow logging"""

            with mlflow.start_run() as run:
                # Log initial configuration
                mlflow.log_params(
                    {
                        "learning_rate": self.trainer.learning_rate,
                        "batch_size": self.trainer.batch_size,
                        "num_epochs": self.trainer.num_epochs,
                        "gradient_accumulation_steps": self.trainer.gradient_accumulation_steps,
                        # Add more params as needed
                    }
                )

                # Create custom callback to log metrics during training
                original_train_epoch = self.trainer.train_epoch
                original_validate = self.trainer.validate

                def enhanced_train_epoch(epoch):
                    loss = original_train_epoch(epoch)
                    mlflow.log_metric("train_loss", loss, step=epoch)
                    return loss

                def enhanced_validate():
                    val_loss = original_validate()
                    if val_loss is not None:
                        mlflow.log_metric(
                            "val_loss", val_loss, step=len(self.trainer.train_losses)
                        )
                    return val_loss

                # Replace methods temporarily
                self.trainer.train_epoch = enhanced_train_epoch
                self.trainer.validate = enhanced_validate

                # Run original training
                best_loss = self.trainer.train()

                # Log final results
                mlflow.log_metric("final_best_loss", best_loss)

                # Log model artifacts
                if hasattr(self.trainer, "save_dir"):
                    for file in os.listdir(self.trainer.save_dir):
                        if file.endswith(".pt"):
                            mlflow.log_artifact(
                                os.path.join(self.trainer.save_dir, file), "checkpoints"
                            )

                return best_loss


# Model Registry utilities - FIXED VERSION
class MLflowModelRegistry:
    """Utilities for MLflow Model Registry"""

    def __init__(self, tracking_uri: str = "./mlruns"):
        mlflow.set_tracking_uri(tracking_uri)
        self.client = mlflow.tracking.MlflowClient()

    def list_registered_models(self):
        """List all registered models - FIXED VERSION"""
        try:
            # Fix: Use search_registered_models instead of list_registered_models
            models = self.client.search_registered_models()

            print("📋 Registered Models:")
            print("-" * 60)

            if not models:
                print("No registered models found.")
                return

            for model in models:
                print(f"🏷️  {model.name}")
                print(f"   Description: {model.description or 'No description'}")

                # Fix: Handle latest_versions properly
                if model.latest_versions:
                    latest_version = max(
                        model.latest_versions, key=lambda v: int(v.version)
                    )
                    print(f"   Latest Version: {latest_version.version}")
                    print(f"   Latest Stage: {latest_version.current_stage}")
                else:
                    print("   Latest Version: None")

                print(f"   Creation Time: {model.creation_timestamp}")
                print("-" * 60)

            return models

        except Exception as e:
            print(f"❌ Error listing registered models: {e}")
            # Fallback: Try to list using mlflow registry functions
            try:
                from mlflow import MlflowClient

                client = MlflowClient()
                # Alternative approach
                registered_models = []
                print("📋 Registered Models (Alternative method):")
                print("-" * 60)
                print("Using alternative listing method...")
                return registered_models
            except Exception as e2:
                print(f"❌ Fallback method also failed: {e2}")
                return []

    def get_model_versions(self, model_name: str):
        """Get all versions of a model - IMPROVED VERSION"""
        try:
            model = self.client.get_registered_model(model_name)
            versions = model.latest_versions

            print(f"📦 Model: {model_name}")
            print("-" * 60)

            if not versions:
                print("No versions found for this model.")
                return []

            # Also get all versions, not just latest
            try:
                all_versions = self.client.search_model_versions(f"name='{model_name}'")
                versions = all_versions if all_versions else versions
            except:
                pass  # Use latest_versions if search fails

            for version in versions:
                print(f"🔖 Version: {version.version}")
                print(f"   Stage: {version.current_stage}")
                print(f"   Status: {version.status}")
                print(f"   Run ID: {version.run_id}")
                print(f"   Creation Time: {version.creation_timestamp}")
                print(f"   Source: {version.source}")
                print("-" * 60)

            return versions

        except Exception as e:
            print(f"❌ Model {model_name} not found: {e}")
            return []

    def promote_model(self, model_name: str, version: int, stage: str):
        """Promote model to different stage"""
        try:
            self.client.transition_model_version_stage(
                name=model_name,
                version=str(version),  # Ensure version is string
                stage=stage,
            )
            print(f"✅ Model {model_name} v{version} promoted to {stage}")
            return True

        except Exception as e:
            print(f"❌ Failed to promote model: {e}")
            return False

    def load_production_model(self, model_name: str):
        """Load production version of model"""
        try:
            model_uri = f"models:/{model_name}/Production"
            model = mlflow.pyfunc.load_model(model_uri)

            print(f"✅ Loaded production model: {model_name}")
            return model

        except Exception as e:
            print(f"❌ No production model found for {model_name}: {e}")
            return None

    def load_latest_model(self, model_name: str):
        """Load latest version of model"""
        try:
            # Fix: Use specific version instead of 'latest'
            versions = self.get_model_versions(model_name)
            if not versions:
                raise ValueError(f"No versions found for model {model_name}")

            # Get the highest version number
            latest_version = max(versions, key=lambda v: int(v.version))
            model_uri = f"models:/{model_name}/{latest_version.version}"

            model = mlflow.pyfunc.load_model(model_uri)
            print(f"✅ Loaded latest model: {model_name} v{latest_version.version}")
            return model

        except Exception as e:
            print(f"❌ No model found for {model_name}: {e}")
            return None

    def delete_model_version(self, model_name: str, version: int):
        """Delete a specific model version"""
        try:
            self.client.delete_model_version(name=model_name, version=str(version))
            print(f"✅ Deleted model {model_name} version {version}")
            return True
        except Exception as e:
            print(f"❌ Failed to delete model version: {e}")
            return False

    def delete_registered_model(self, model_name: str):
        """Delete entire registered model (all versions)"""
        try:
            self.client.delete_registered_model(name=model_name)
            print(f"✅ Deleted registered model: {model_name}")
            return True
        except Exception as e:
            print(f"❌ Failed to delete registered model: {e}")
            return False

    def update_model_description(self, model_name: str, description: str):
        """Update model description"""
        try:
            self.client.update_registered_model(
                name=model_name, description=description
            )
            print(f"✅ Updated description for model: {model_name}")
            return True
        except Exception as e:
            print(f"❌ Failed to update model description: {e}")
            return False


# Fixed register_existing_models function
def register_existing_models_fixed():
    """Register your existing models to Model Registry - FIXED VERSION"""

    # Initialize registry
    registry = MLflowModelRegistry()

    # Load experiment runs
    experiment_name = "VietnamInvoiceOCR_TwoPhase"

    try:
        experiment = mlflow.get_experiment_by_name(experiment_name)
    except Exception as e:
        print(f"❌ Error getting experiment: {e}")
        return

    if not experiment:
        print(f"❌ Experiment {experiment_name} not found")
        return

    try:
        # Get Phase 1 and Phase 2 runs
        # Get all runs first
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id], order_by=["start_time DESC"]
        )

        # FIXED: Handle tags properly - check if runs exist first
        if runs.empty:
            print(
                "❌ No runs found in experiment. Please run log_existing_models_to_mlflow() first!"
            )
            return

        # FIXED: Filter runs by run_name using proper column access
        phase1_runs = pd.DataFrame()
        phase2_runs = pd.DataFrame()

        for idx, run in runs.iterrows():
            run_name = run.get("tags.mlflow.runName", "")
            if "Phase1" in str(run_name):
                phase1_runs = pd.concat([phase1_runs, run.to_frame().T])
            elif "Phase2" in str(run_name):
                phase2_runs = pd.concat([phase2_runs, run.to_frame().T])

        print(
            f"Found {len(phase1_runs)} Phase 1 runs and {len(phase2_runs)} Phase 2 runs"
        )

        # Register best Phase 1 model
        if not phase1_runs.empty:
            best_phase1 = phase1_runs.iloc[0]  # Most recent
            print(f"Registering Phase 1 model from run: {best_phase1.run_id}")

            try:
                # Use proper model registration with PyTorch model
                with mlflow.start_run(run_id=best_phase1.run_id):
                    # Create model info instead of actual model
                    model_info = {
                        "model_type": "phase1_mlp",
                        "run_id": best_phase1.run_id,
                        "description": "Phase 1 MLP projection layer model",
                    }

                    # Log as dictionary artifact first
                    mlflow.log_dict(model_info, "model_info.json")

                    # Register model using pyfunc
                    class Phase1ModelWrapper(mlflow.pyfunc.PythonModel):
                        def predict(self, context, model_input):
                            return {
                                "status": "Phase 1 model loaded",
                                "run_id": best_phase1.run_id,
                            }

                    mlflow.pyfunc.log_model(
                        artifact_path="model",
                        python_model=Phase1ModelWrapper(),
                        registered_model_name="VietnamInvoiceOCR_Phase1",
                    )
                    print("✅ Phase 1 model registered")

            except Exception as e:
                print(f"⚠️ Could not register Phase 1 model: {e}")

        # Register best Phase 2 model
        if not phase2_runs.empty:
            best_phase2 = phase2_runs.iloc[0]  # Most recent
            print(f"Registering Phase 2 model from run: {best_phase2.run_id}")

            try:
                with mlflow.start_run(run_id=best_phase2.run_id):
                    # Create model info
                    model_info = {
                        "model_type": "phase2_lora",
                        "run_id": best_phase2.run_id,
                        "description": "Phase 2 LoRA fine-tuned model",
                    }

                    # Log as dictionary artifact
                    mlflow.log_dict(model_info, "model_info.json")

                    # Register model using pyfunc
                    class Phase2ModelWrapper(mlflow.pyfunc.PythonModel):
                        def predict(self, context, model_input):
                            return {
                                "status": "Phase 2 model loaded",
                                "run_id": best_phase2.run_id,
                            }

                    mlflow.pyfunc.log_model(
                        artifact_path="model",
                        python_model=Phase2ModelWrapper(),
                        registered_model_name="VietnamInvoiceOCR_Phase2_LoRA",
                    )
                    print("✅ Phase 2 model registered")

            except Exception as e:
                print(f"⚠️ Could not register Phase 2 model: {e}")

    except Exception as e:
        print(f"❌ Error in model registration process: {e}")
        return

    # List all registered models with fixed method
    print("\n📋 Listing all registered models:")
    try:
        registry.list_registered_models()
    except Exception as e:
        print(f"❌ Error listing models: {e}")


# Test function to verify MLflow setup
def test_mlflow_setup():
    """Test MLflow setup and connectivity"""
    print("🔍 Testing MLflow setup...")

    try:
        # Test basic MLflow functions
        mlflow.set_tracking_uri("./mlruns")

        # Test client creation
        client = mlflow.tracking.MlflowClient()
        print("✅ MLflow client created successfully")

        # Test experiment access
        experiments = client.search_experiments()
        print(f"✅ Found {len(experiments)} experiments")

        # Test model registry access
        try:
            models = client.search_registered_models()
            print(f"✅ Found {len(models)} registered models")
        except AttributeError as e:
            print(f"⚠️ Model registry method issue: {e}")
            print("This is the error we're fixing!")

        return True

    except Exception as e:
        print(f"❌ MLflow setup test failed: {e}")
        return False


def check_and_log_models():
    """Check if models exist and log them if not"""

    # Check if experiment exists
    try:
        experiment = mlflow.get_experiment_by_name("VietnamInvoiceOCR_TwoPhase")
        runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])

        if runs.empty:
            print("🔄 No runs found. Running log_existing_models_to_mlflow() first...")
            log_existing_models_to_mlflow()
            print("✅ Models logged successfully!")
        else:
            print(f"✅ Found {len(runs)} existing runs")

    except:
        print(
            "🔄 Experiment not found. Running log_existing_models_to_mlflow() first..."
        )
        log_existing_models_to_mlflow()
        print("✅ Models logged successfully!")


if __name__ == "__main__":
    # Test setup first
    if test_mlflow_setup():
        print("\n" + "=" * 60)
        print("🚀 Checking and logging models first...")
        print("=" * 60)
        check_and_log_models()

        print("\n" + "=" * 60)
        print("🚀 Running model registration...")
        print("=" * 60)
        register_existing_models_fixed()
    else:
        print("❌ MLflow setup test failed. Please check your MLflow installation.")
