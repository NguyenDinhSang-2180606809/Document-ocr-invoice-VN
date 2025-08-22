import torch
import torch.nn as nn
from PIL import Image
import numpy as np
import pandas as pd
import os
from typing import Dict, List, Tuple
import json
import logging
from peft import PeftModel
import matplotlib.pyplot as plt
from datetime import datetime
import time
from tqdm import tqdm
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import editdistance
import csv
import mlflow
import mlflow.pytorch

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Phase2ComprehensiveTester:
    """
    Comprehensive tester for Phase 2 trained model
    Evaluates on test.csv with metrics: Loss, F1, Accuracy, CER
    """

    def __init__(
        self,
        base_model_path: str = None,
        lora_adapter_path: str = "./checkpoints_phase2_lora/best_lora_adapter",
        checkpoint_path: str = "./checkpoints_phase2_lora/best_model.pt",
        device: str = "auto",
    ):
        """
        Initialize Phase 2 comprehensive tester

        Args:
            base_model_path: Path to base model
            lora_adapter_path: Path to trained LoRA adapter
            checkpoint_path: Path to full checkpoint
            device: Device to run on
        """
        self.lora_adapter_path = lora_adapter_path
        self.checkpoint_path = checkpoint_path
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and device == "auto" else device
        )

        logger.info(f"🔧 Initializing Phase 2 Comprehensive Tester on {self.device}")

        # Load model
        self.model = self._load_trained_model()

        # Test configurations
        self.test_prompts = [
            "Extracted exact text:",
        ]

        # MLflow setup
        self.experiment_name = (
            "VietnamInvoiceOCR_TwoPhase"  # Match your experiment name
        )
        mlflow.set_experiment(self.experiment_name)

    def clean_qwen_output(self, generated_text: str) -> str:
        """
        Clean Qwen output để loại bỏ các prefix không mong muốn
        """
        if not generated_text:
            return ""

        cleaned_text = generated_text.strip()

        # Loại bỏ các prefix thường gặp từ Qwen
        unwanted_prefixes = [
            "Question:",
            "Question ",
            "question:",
            "question ",
            "Text:",
            "text:",
            "OCR Result:",
            "OCR result:",
            "ocr result:",
            "Extracted text:",
            "extracted text:",
            "Extracted exact text:",
            "extracted exact text:",
            "Vietnamese text:",
            "vietnamese text:",
            "Document text:",
            "document text:",
            "Content:",
            "content:",
            "Read:",
            "read:",
            "Output:",
            "output:",
            "Result:",
            "result:",
        ]

        # Loại bỏ prefix
        for prefix in unwanted_prefixes:
            if cleaned_text.lower().startswith(prefix.lower()):
                cleaned_text = cleaned_text[len(prefix) :].strip()
                break

        # Loại bỏ dấu ? thừa (chỉ khi không phải câu hỏi thật)
        vietnamese_question_words = [
            "gì",
            "nào",
            "ai",
            "đâu",
            "khi",
            "sao",
            "thế",
            "bao",
            "có",
        ]
        if cleaned_text.endswith("?"):
            is_real_question = any(
                word in cleaned_text.lower() for word in vietnamese_question_words
            )
            if not is_real_question:
                cleaned_text = cleaned_text[:-1].strip()

        # Loại bỏ các ký tự thừa ở đầu
        while cleaned_text and cleaned_text[0] in ["-", ":", ">", "•", "*"]:
            cleaned_text = cleaned_text[1:].strip()

        return cleaned_text

    def _load_trained_model(self):
        """Load Phase 2 trained model with LoRA adapter"""
        try:
            # Import base model
            from demo3 import VietnamInvoiceOCRModel

            logger.info("📦 Loading base model...")
            model = VietnamInvoiceOCRModel(freeze_vision=True, freeze_qwen=False)

            # Load checkpoint if exists
            if os.path.exists(self.checkpoint_path):
                logger.info(f"📂 Loading checkpoint from {self.checkpoint_path}")
                checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

                # Load MLP weights
                missing_keys, unexpected_keys = model.load_state_dict(
                    checkpoint["model_state_dict"], strict=False
                )

                if missing_keys:
                    logger.warning(f"⚠️ Missing keys: {len(missing_keys)} keys")
                if unexpected_keys:
                    logger.warning(f"⚠️ Unexpected keys: {len(unexpected_keys)} keys")

                logger.info("✅ Base model loaded successfully")

                # Log training info
                if "loss" in checkpoint:
                    logger.info(f"📊 Checkpoint loss: {checkpoint['loss']:.6f}")
                if "epoch" in checkpoint:
                    logger.info(f"📊 Trained epochs: {checkpoint['epoch']}")

            # Load LoRA adapter if exists
            if os.path.exists(self.lora_adapter_path):
                logger.info(f"🔧 Loading LoRA adapter from {self.lora_adapter_path}")

                # Load LoRA adapter into Qwen model
                model.qwen_model = PeftModel.from_pretrained(
                    model.qwen_model,
                    self.lora_adapter_path,
                    is_trainable=False,  # Inference mode
                )

                logger.info("✅ LoRA adapter loaded successfully")
                model.qwen_model.print_trainable_parameters()
            else:
                logger.warning(f"⚠️ LoRA adapter not found at {self.lora_adapter_path}")

            # Move to device and set eval mode
            model.to(self.device)
            model.eval()

            logger.info("🎯 Model ready for testing!")
            return model

        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}")
            raise

    def load_test_data(self, test_csv_path: str) -> List[Dict]:
        """
        Load test data from CSV file

        Args:
            test_csv_path: Path to test.csv file

        Returns:
            List of test samples with image_path and ground_truth
        """
        logger.info(f"📂 Loading test data from {test_csv_path}")

        test_samples = []

        try:
            with open(test_csv_path, "r", encoding="utf-8") as f:
                csv_reader = csv.reader(f)

                for idx, row in enumerate(csv_reader):
                    if len(row) != 2:
                        logger.warning(f"⚠️ Invalid row {idx}: {row}")
                        continue

                    image_path, ground_truth = row

                    # Check if image exists
                    if not os.path.exists(image_path):
                        logger.warning(f"⚠️ Image not found: {image_path}")
                        continue

                    test_samples.append(
                        {
                            "image_path": image_path,
                            "ground_truth": ground_truth.strip(),
                            "sample_id": idx,
                        }
                    )

            logger.info(f"✅ Loaded {len(test_samples)} valid test samples")
            return test_samples

        except Exception as e:
            logger.error(f"❌ Failed to load test data: {e}")
            raise

    def compute_training_style_loss(self, batch_data):
        """
        Compute loss using training-style approach
        """
        try:
            images = batch_data["images"]
            input_ids = batch_data["input_ids"].to(self.device)
            attention_mask = batch_data["attention_mask"].to(self.device)
            labels = batch_data["labels"].to(self.device)

            # Set model modes
            self.model.vision_model.eval()
            self.model.vision_projection.eval()

            with torch.no_grad():
                # Encode images
                vision_features = self.model.encode_image(images)
                vision_outputs = vision_features["pooled_features"]

                # Project features
                projected_features = self.model.vision_projection(vision_outputs)

                # Stability checks
                if (
                    torch.isnan(projected_features).any()
                    or torch.isinf(projected_features).any()
                ):
                    logger.warning("NaN/Inf detected in projected features")
                    return None

                projected_features = torch.clamp(projected_features, -10.0, 10.0)

                # Find image token positions
                image_token_id = self.model.image_token_id
                image_positions = input_ids == image_token_id

                if not image_positions.any():
                    logger.warning("No image tokens found")
                    return None

                # Get text embeddings
                inputs_embeds = self.model.qwen_model.get_input_embeddings()(input_ids)

                # Replace image tokens with projected features
                for batch_idx in range(input_ids.size(0)):
                    img_pos = image_positions[batch_idx].nonzero(as_tuple=True)[0]
                    if len(img_pos) > 0:
                        inputs_embeds[batch_idx, img_pos[0]] = projected_features[
                            batch_idx
                        ]

                # Forward through LoRA-enabled Qwen
                outputs = self.model.qwen_model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    labels=labels,
                    return_dict=True,
                )

                return {
                    "loss": outputs.loss,
                    "logits": outputs.logits,
                    "inputs_embeds": inputs_embeds,
                    "projected_features": projected_features,
                    "outputs": outputs,
                }

        except Exception as e:
            logger.error(f"Error in training-style loss computation: {e}")
            return None

    def test_single_sample(
        self,
        image_path: str,
        ground_truth: str,
        prompt: str = "Text:",
        max_length: int = 256,
    ) -> Dict:
        """
        Test single sample and return comprehensive results
        """
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert("RGB")
            original_size = image.size

            # Resize if needed
            max_size = 512
            if max(image.size) > max_size:
                ratio = max_size / max(image.size)
                new_size = tuple(int(dim * ratio) for dim in image.size)
                image = image.resize(new_size, Image.Resampling.LANCZOS)

            # Create training-style batch data
            full_prompt = (
                f"<|vision_start|><image><|vision_end|>\n{prompt} {ground_truth}"
            )

            # Tokenize
            tokenizer = self.model.qwen_tokenizer
            encoding = tokenizer(
                full_prompt,
                return_tensors="pt",
                padding=False,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            ).to(self.device)

            input_ids = encoding["input_ids"]
            attention_mask = encoding["attention_mask"]

            # Create labels with proper masking
            labels = input_ids.clone()
            image_token_id = self.model.image_token_id
            vision_token_ids = {image_token_id}

            # Mask vision tokens
            for i in range(input_ids.shape[1]):
                if input_ids[0, i].item() in vision_token_ids:
                    labels[0, i] = -100

            # Mask prompt tokens
            vision_end_found = False
            prompt_tokens_to_mask = 5
            mask_count = 0

            for i in range(input_ids.shape[1]):
                if input_ids[0, i].item() == image_token_id:
                    vision_end_found = True
                    continue

                if vision_end_found and mask_count < prompt_tokens_to_mask:
                    token_text = tokenizer.decode(
                        [input_ids[0, i].item()], skip_special_tokens=False
                    )
                    if not any(ord(ch) > 127 for ch in token_text):
                        labels[0, i] = -100
                        mask_count += 1
                    else:
                        break

            # Prepare batch data
            batch_data = {
                "images": [image],
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }

            # Training-style inference
            start_time = time.time()
            result = self.compute_training_style_loss(batch_data)

            if result is None:
                return None

            inference_time = time.time() - start_time

            # Extract predictions from logits
            logits = result["logits"]
            loss = result["loss"]

            # Get predicted tokens from logits (where labels != -100)
            predicted_tokens = []
            predicted_text_parts = []

            for i in range(input_ids.shape[1]):
                if labels[0, i].item() != -100:
                    predicted_logit = logits[0, i, :]
                    predicted_token_id = torch.argmax(predicted_logit, dim=-1).item()
                    predicted_tokens.append(predicted_token_id)

                    token_text = tokenizer.decode(
                        [predicted_token_id], skip_special_tokens=True
                    )
                    predicted_text_parts.append(token_text)

            # Get raw predicted text
            raw_predicted_text = "".join(predicted_text_parts).strip()

            # Apply cleaning
            cleaned_predicted_text = self.clean_qwen_output(raw_predicted_text)

            return {
                "image_path": image_path,
                "ground_truth": ground_truth,
                # "raw_predicted_text": raw_predicted_text,
                "predicted_text": cleaned_predicted_text,
                "loss": loss.item(),
                "inference_time": inference_time,
                "prompt": prompt,
                "technical_info": {
                    "input_length": input_ids.shape[1],
                    "learnable_tokens": (labels != -100).sum().item(),
                    "predicted_tokens": len(predicted_tokens),
                    "image_size": image.size,
                    "original_size": original_size,
                },
            }

        except Exception as e:
            logger.error(f"Error testing sample {image_path}: {e}")
            return None

    def calculate_metrics(self, ground_truth: str, predicted_text: str) -> Dict:
        """
        Calculate comprehensive metrics: F1, Accuracy, CER
        """
        # Normalize texts
        gt_normalized = ground_truth.lower().strip()
        pred_normalized = predicted_text.lower().strip()

        # Exact match accuracy
        exact_match = gt_normalized == pred_normalized

        # Word-level metrics
        gt_words = gt_normalized.split()
        pred_words = pred_normalized.split()

        # F1 Score (word-level)
        if not gt_words and not pred_words:
            precision = recall = f1 = 1.0
        elif not pred_words:
            precision = recall = f1 = 0.0
        elif not gt_words:
            precision = recall = f1 = 0.0
        else:
            common_words = set(gt_words) & set(pred_words)
            precision = len(common_words) / len(pred_words)
            recall = len(common_words) / len(gt_words)
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0
            )

        # Character Error Rate (CER)
        edit_distance = editdistance.eval(gt_normalized, pred_normalized)
        cer = edit_distance / max(len(gt_normalized), 1)

        # Character-level accuracy
        max_len = max(len(gt_normalized), len(pred_normalized))
        if max_len == 0:
            char_accuracy = 1.0
        else:
            matching_chars = sum(
                c1 == c2 for c1, c2 in zip(gt_normalized, pred_normalized)
            )
            char_accuracy = matching_chars / max_len

        return {
            "exact_match": exact_match,
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
            "cer": cer,
            "char_accuracy": char_accuracy,
            "edit_distance": edit_distance,
        }

    def evaluate_test_dataset(
        self,
        test_csv_path: str,
        output_dir: str = "./test_results",
        sample_limit: int = None,
    ) -> Dict:
        """
        Evaluate entire test dataset

        Args:
            test_csv_path: Path to test.csv
            output_dir: Directory to save results
            sample_limit: Limit number of samples for testing (None = all)
        """
        logger.info(f"🎯 Starting comprehensive evaluation")

        # Set MLflow experiment
        experiment_name = "VietnamInvoiceOCR_TwoPhase"
        mlflow.set_experiment(experiment_name)

        logger.info(f"🎯 Starting comprehensive evaluation")

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Load test data
        test_samples = self.load_test_data(test_csv_path)

        if sample_limit:
            test_samples = test_samples[:sample_limit]
            logger.info(f"📊 Limited to {len(test_samples)} samples for testing")

        # Test each prompt
        all_results = {}

        for prompt in self.test_prompts:
            logger.info(f"🔄 Testing with prompt: '{prompt}'")

            prompt_results = []
            failed_samples = 0

            progress_bar = tqdm(test_samples, desc=f"Testing {prompt}")

            for sample in progress_bar:
                result = self.test_single_sample(
                    image_path=sample["image_path"],
                    ground_truth=sample["ground_truth"],
                    prompt=prompt,
                )

                if result is None:
                    failed_samples += 1
                    progress_bar.set_postfix({"failed": failed_samples})
                    continue

                # Calculate metrics
                metrics = self.calculate_metrics(
                    ground_truth=sample["ground_truth"],
                    predicted_text=result["predicted_text"],
                )

                # Combine results
                combined_result = {
                    **result,
                    **metrics,
                    "sample_id": sample["sample_id"],
                }

                prompt_results.append(combined_result)

                # Update progress
                if len(prompt_results) > 0:
                    avg_f1 = np.mean([r["f1_score"] for r in prompt_results])
                    avg_cer = np.mean([r["cer"] for r in prompt_results])
                    progress_bar.set_postfix(
                        {
                            "avg_f1": f"{avg_f1:.3f}",
                            "avg_cer": f"{avg_cer:.3f}",
                            "failed": failed_samples,
                        }
                    )

            all_results[prompt] = prompt_results
            logger.info(
                f"✅ Completed {prompt}: {len(prompt_results)} successful, {failed_samples} failed"
            )

        # Generate comprehensive report
        report = self.generate_comprehensive_report(all_results, output_dir)

        # ==== THÊM PHẦN NÀY ====
        # Log evaluation results to MLflow
        self._log_evaluation_to_mlflow(all_results, report)

        logger.info(f"🎉 Evaluation completed! Results saved in {output_dir}")
        return report

    def generate_comprehensive_report(self, all_results: Dict, output_dir: str) -> Dict:
        """
        Generate comprehensive evaluation report
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Calculate summary statistics
        summary_stats = {}
        detailed_results = []

        for prompt, results in all_results.items():
            if not results:
                continue

            # Calculate aggregate metrics
            losses = [r["loss"] for r in results]
            f1_scores = [r["f1_score"] for r in results]
            exact_matches = [r["exact_match"] for r in results]
            cer_scores = [r["cer"] for r in results]
            char_accuracies = [r["char_accuracy"] for r in results]
            inference_times = [r["inference_time"] for r in results]

            summary_stats[prompt] = {
                "total_samples": len(results),
                "avg_loss": np.mean(losses),
                "std_loss": np.std(losses),
                "avg_f1": np.mean(f1_scores),
                "std_f1": np.std(f1_scores),
                "accuracy": np.mean(exact_matches),
                "avg_cer": np.mean(cer_scores),
                "std_cer": np.std(cer_scores),
                "avg_char_accuracy": np.mean(char_accuracies),
                "avg_inference_time": np.mean(inference_times),
                "best_f1": np.max(f1_scores),
                "worst_cer": np.max(cer_scores),
                "best_cer": np.min(cer_scores),
            }

            # Add to detailed results
            for result in results:
                detailed_results.append({"prompt": prompt, **result})

        # Find best performing prompt
        best_prompt = max(
            summary_stats.keys(), key=lambda p: summary_stats[p]["avg_f1"]
        )

        # Save detailed results to CSV
        detailed_df = pd.DataFrame(detailed_results)
        detailed_csv_path = os.path.join(
            output_dir, f"detailed_results_{timestamp}.csv"
        )
        detailed_df.to_csv(detailed_csv_path, index=False, encoding="utf-8")

        # Save summary statistics
        summary_df = pd.DataFrame(summary_stats).T
        summary_csv_path = os.path.join(
            output_dir, f"summary_statistics_{timestamp}.csv"
        )
        summary_df.to_csv(summary_csv_path, index=True, encoding="utf-8")

        # Generate text report
        report_path = os.path.join(output_dir, f"evaluation_report_{timestamp}.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("=" * 100 + "\n")
            f.write("PHASE 2 MODEL COMPREHENSIVE EVALUATION REPORT\n")
            f.write("=" * 100 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Device: {self.device}\n")
            f.write(f"Total prompts tested: {len(self.test_prompts)}\n")
            f.write(f"Total samples processed: {len(detailed_results)}\n")
            f.write(f"Best performing prompt: '{best_prompt}'\n\n")

            f.write("SUMMARY STATISTICS BY PROMPT\n")
            f.write("=" * 50 + "\n")

            for prompt, stats in summary_stats.items():
                marker = "🏆 " if prompt == best_prompt else "   "
                f.write(f"\n{marker}PROMPT: '{prompt}'\n")
                f.write("-" * 40 + "\n")
                f.write(f"Samples: {stats['total_samples']}\n")
                f.write(
                    f"Average Loss: {stats['avg_loss']:.6f} ± {stats['std_loss']:.6f}\n"
                )
                f.write(f"Average F1: {stats['avg_f1']:.4f} ± {stats['std_f1']:.4f}\n")
                f.write(f"Exact Match Accuracy: {stats['accuracy']:.4f}\n")
                f.write(
                    f"Average CER: {stats['avg_cer']:.4f} ± {stats['std_cer']:.4f}\n"
                )
                f.write(f"Average Char Accuracy: {stats['avg_char_accuracy']:.4f}\n")
                f.write(f"Average Inference Time: {stats['avg_inference_time']:.3f}s\n")
                f.write(f"Best F1: {stats['best_f1']:.4f}\n")
                f.write(f"Best CER: {stats['best_cer']:.4f}\n")

            # Overall best performance
            f.write(f"\n" + "=" * 50 + "\n")
            f.write("BEST OVERALL PERFORMANCE\n")
            f.write("=" * 50 + "\n")
            best_stats = summary_stats[best_prompt]
            f.write(f"Best Prompt: '{best_prompt}'\n")
            f.write(f"F1 Score: {best_stats['avg_f1']:.4f}\n")
            f.write(f"Exact Match Accuracy: {best_stats['accuracy']:.4f}\n")
            f.write(f"Character Error Rate: {best_stats['avg_cer']:.4f}\n")
            f.write(f"Average Loss: {best_stats['avg_loss']:.6f}\n")

            # Error analysis
            f.write(f"\n" + "=" * 50 + "\n")
            f.write("ERROR ANALYSIS\n")
            f.write("=" * 50 + "\n")

            best_results = all_results[best_prompt]

            # Worst performing samples
            worst_samples = sorted(best_results, key=lambda x: x["f1_score"])[:5]
            f.write("WORST 5 SAMPLES (by F1 score):\n")
            for i, sample in enumerate(worst_samples, 1):
                f.write(
                    f"\n{i}. F1: {sample['f1_score']:.3f}, CER: {sample['cer']:.3f}\n"
                )
                f.write(f"   Ground Truth: '{sample['ground_truth']}'\n")
                f.write(f"   Predicted: '{sample['predicted_text']}'\n")
                f.write(f"   Image: {os.path.basename(sample['image_path'])}\n")

            # Best performing samples
            best_samples = sorted(
                best_results, key=lambda x: x["f1_score"], reverse=True
            )[:5]
            f.write(f"\n\nBEST 5 SAMPLES (by F1 score):\n")
            for i, sample in enumerate(best_samples, 1):
                f.write(
                    f"\n{i}. F1: {sample['f1_score']:.3f}, CER: {sample['cer']:.3f}\n"
                )
                f.write(f"   Ground Truth: '{sample['ground_truth']}'\n")
                f.write(f"   Predicted: '{sample['predicted_text']}'\n")
                f.write(f"   Image: {os.path.basename(sample['image_path'])}\n")

        # Create visualization plots
        self.create_evaluation_plots(all_results, summary_stats, output_dir, timestamp)

        logger.info(f"📊 Evaluation plots saved to {output_dir}")

        # Return comprehensive report
        report = {
            "summary_statistics": summary_stats,
            "best_prompt": best_prompt,
            "detailed_results": detailed_results,
            "files_generated": {
                "detailed_csv": detailed_csv_path,
                "summary_csv": summary_csv_path,
                "report": report_path,
            },
            "total_samples": len(detailed_results),
            "prompts_tested": len(self.test_prompts),
        }

        # Log to MLflow (sau khi đã tạo report)
        self._log_evaluation_to_mlflow(all_results, report)

        return report

    def _log_evaluation_to_mlflow(self, all_results, report):
        """Log comprehensive evaluation results to MLflow"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            with mlflow.start_run(run_name=f"Phase2_Evaluation_{timestamp}"):
                # Log model configuration
                mlflow.log_param("lora_adapter_path", self.lora_adapter_path)
                mlflow.log_param("checkpoint_path", self.checkpoint_path)
                mlflow.log_param("device", str(self.device))
                mlflow.log_param("timestamp", timestamp)
                mlflow.log_param("total_prompts", report["prompts_tested"])
                mlflow.log_param("total_samples", report["total_samples"])
                mlflow.log_param("best_prompt", report["best_prompt"])

                # Lấy summary_stats từ report
                summary_stats = report["summary_statistics"]

                # Log summary metrics for each prompt
                for prompt, stats in summary_stats.items():
                    prompt_key = (
                        prompt.replace(" ", "_").replace(":", "").replace(",", "")
                    )

                    # Log main metrics
                    mlflow.log_metric(f"{prompt_key}_avg_loss", stats["avg_loss"])
                    mlflow.log_metric(f"{prompt_key}_avg_f1", stats["avg_f1"])
                    mlflow.log_metric(f"{prompt_key}_accuracy", stats["accuracy"])
                    mlflow.log_metric(f"{prompt_key}_avg_cer", stats["avg_cer"])
                    mlflow.log_metric(
                        f"{prompt_key}_avg_char_accuracy", stats["avg_char_accuracy"]
                    )
                    mlflow.log_metric(
                        f"{prompt_key}_avg_inference_time", stats["avg_inference_time"]
                    )

                    # Log best/worst metrics
                    mlflow.log_metric(f"{prompt_key}_best_f1", stats["best_f1"])
                    mlflow.log_metric(f"{prompt_key}_best_cer", stats["best_cer"])
                    mlflow.log_metric(f"{prompt_key}_worst_cer", stats["worst_cer"])

                # Log overall best performance
                best_stats = summary_stats[report["best_prompt"]]
                mlflow.log_metric("overall_best_f1", best_stats["avg_f1"])
                mlflow.log_metric("overall_best_accuracy", best_stats["accuracy"])
                mlflow.log_metric("overall_best_cer", best_stats["avg_cer"])
                mlflow.log_metric("overall_best_loss", best_stats["avg_loss"])

                # Create and log evaluation tables
                for prompt, results in all_results.items():
                    if not results:
                        continue

                    # Create evaluation DataFrame
                    eval_data = []
                    for result in results:
                        eval_data.append(
                            {
                                "sample_id": result["sample_id"],
                                "image_path": os.path.basename(result["image_path"]),
                                "ground_truth": result["ground_truth"],
                                "predicted_text": result["predicted_text"],
                                "loss": round(result["loss"], 6),
                                "f1_score": round(result["f1_score"], 4),
                                "exact_match": result["exact_match"],
                                "cer": round(result["cer"], 4),
                                "char_accuracy": round(result["char_accuracy"], 4),
                                "inference_time": round(result["inference_time"], 3),
                            }
                        )

                    # Convert to DataFrame and log
                    import pandas as pd

                    eval_df = pd.DataFrame(eval_data)

                    prompt_key = (
                        prompt.replace(" ", "_").replace(":", "").replace(",", "")
                    )
                    mlflow.log_table(
                        data=eval_df, artifact_file=f"evaluation_{prompt_key}.json"
                    )

                # Log artifacts from files_generated in report
                if "files_generated" in report:
                    files = report["files_generated"]

                    # Log CSV files
                    if "detailed_csv" in files and os.path.exists(
                        files["detailed_csv"]
                    ):
                        mlflow.log_artifact(files["detailed_csv"])
                    if "summary_csv" in files and os.path.exists(files["summary_csv"]):
                        mlflow.log_artifact(files["summary_csv"])

                    # Log text report
                    if "report" in files and os.path.exists(files["report"]):
                        mlflow.log_artifact(files["report"])

                logger.info(f"✅ Successfully logged evaluation results to MLflow")
                logger.info(
                    f"📊 Logged {report['total_samples']} samples across {report['prompts_tested']} prompts"
                )

        except Exception as e:
            logger.error(f"❌ Failed to log evaluation to MLflow: {e}")
            import traceback

            logger.error(traceback.format_exc())

    def create_evaluation_plots(
        self, all_results: Dict, summary_stats: Dict, output_dir: str, timestamp: str
    ):
        """
        Create visualization plots for evaluation results
        """
        try:
            # Set up plotting style
            plt.style.use("default")
            sns.set_palette("husl")

            # Create figure with subplots
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle(
                "Phase 2 Model Evaluation Results", fontsize=16, fontweight="bold"
            )

            # Prepare data
            prompts = list(summary_stats.keys())
            f1_scores = [summary_stats[p]["avg_f1"] for p in prompts]
            cer_scores = [summary_stats[p]["avg_cer"] for p in prompts]
            accuracies = [summary_stats[p]["accuracy"] for p in prompts]
            losses = [summary_stats[p]["avg_loss"] for p in prompts]
            inference_times = [summary_stats[p]["avg_inference_time"] for p in prompts]

            # 1. F1 Scores by Prompt
            axes[0, 0].bar(prompts, f1_scores, color="skyblue", alpha=0.7)
            axes[0, 0].set_title("Average F1 Score by Prompt")
            axes[0, 0].set_ylabel("F1 Score")
            axes[0, 0].tick_params(axis="x", rotation=45)
            axes[0, 0].grid(True, alpha=0.3)

            # Add value labels on bars
            for i, v in enumerate(f1_scores):
                axes[0, 0].text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom")

            # 2. Character Error Rate by Prompt
            axes[0, 1].bar(prompts, cer_scores, color="lightcoral", alpha=0.7)
            axes[0, 1].set_title("Average CER by Prompt")
            axes[0, 1].set_ylabel("Character Error Rate")
            axes[0, 1].tick_params(axis="x", rotation=45)
            axes[0, 1].grid(True, alpha=0.3)

            for i, v in enumerate(cer_scores):
                axes[0, 1].text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom")

            # 3. Exact Match Accuracy by Prompt
            axes[0, 2].bar(prompts, accuracies, color="lightgreen", alpha=0.7)
            axes[0, 2].set_title("Exact Match Accuracy by Prompt")
            axes[0, 2].set_ylabel("Accuracy")
            axes[0, 2].tick_params(axis="x", rotation=45)
            axes[0, 2].grid(True, alpha=0.3)

            for i, v in enumerate(accuracies):
                axes[0, 2].text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom")

            # 4. Average Loss by Prompt
            axes[1, 0].bar(prompts, losses, color="gold", alpha=0.7)
            axes[1, 0].set_title("Average Loss by Prompt")
            axes[1, 0].set_ylabel("Loss")
            axes[1, 0].tick_params(axis="x", rotation=45)
            axes[1, 0].grid(True, alpha=0.3)

            for i, v in enumerate(losses):
                axes[1, 0].text(i, v + 0.001, f"{v:.4f}", ha="center", va="bottom")

            # 5. Inference Time by Prompt
            axes[1, 1].bar(prompts, inference_times, color="plum", alpha=0.7)
            axes[1, 1].set_title("Average Inference Time by Prompt")
            axes[1, 1].set_ylabel("Time (seconds)")
            axes[1, 1].tick_params(axis="x", rotation=45)
            axes[1, 1].grid(True, alpha=0.3)

            for i, v in enumerate(inference_times):
                axes[1, 1].text(i, v + 0.01, f"{v:.3f}s", ha="center", va="bottom")

            # 6. F1 vs CER Scatter Plot
            best_prompt = max(
                summary_stats.keys(), key=lambda p: summary_stats[p]["avg_f1"]
            )
            best_results = all_results[best_prompt]

            if best_results:
                f1_vals = [
                    r["f1_score"] for r in best_results[:100]
                ]  # Limit for readability
                cer_vals = [r["cer"] for r in best_results[:100]]

                scatter = axes[1, 2].scatter(
                    cer_vals, f1_vals, alpha=0.6, color="darkblue"
                )
                axes[1, 2].set_title(f"F1 vs CER Scatter (Best Prompt: {best_prompt})")
                axes[1, 2].set_xlabel("Character Error Rate")
                axes[1, 2].set_ylabel("F1 Score")
                axes[1, 2].grid(True, alpha=0.3)

                # Add trend line
                z = np.polyfit(cer_vals, f1_vals, 1)
                p = np.poly1d(z)
                axes[1, 2].plot(
                    sorted(cer_vals), p(sorted(cer_vals)), "r--", alpha=0.8, linewidth=2
                )

            plt.tight_layout()
            plot_path = os.path.join(output_dir, f"evaluation_plots_{timestamp}.png")
            plt.savefig(plot_path, dpi=300, bbox_inches="tight")
            plt.close()

            # Create additional distribution plots
            self.create_distribution_plots(all_results, output_dir, timestamp)

            logger.info(f"📊 Evaluation plots saved to {output_dir}")

        except Exception as e:
            logger.error(f"❌ Failed to create evaluation plots: {e}")

    def create_distribution_plots(
        self, all_results: Dict, output_dir: str, timestamp: str
    ):
        """
        Create distribution plots for metrics
        """
        try:
            # Find best prompt
            best_prompt = None
            best_f1 = 0
            for prompt, results in all_results.items():
                if results:
                    avg_f1 = np.mean([r["f1_score"] for r in results])
                    if avg_f1 > best_f1:
                        best_f1 = avg_f1
                        best_prompt = prompt

            if not best_prompt:
                return

            best_results = all_results[best_prompt]

            # Create distribution plots
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle(
                f'Metric Distributions for Best Prompt: "{best_prompt}"',
                fontsize=14,
                fontweight="bold",
            )

            # F1 Score Distribution
            f1_scores = [r["f1_score"] for r in best_results]
            axes[0, 0].hist(
                f1_scores, bins=30, alpha=0.7, color="skyblue", edgecolor="black"
            )
            axes[0, 0].axvline(
                np.mean(f1_scores),
                color="red",
                linestyle="--",
                linewidth=2,
                label=f"Mean: {np.mean(f1_scores):.3f}",
            )
            axes[0, 0].set_title("F1 Score Distribution")
            axes[0, 0].set_xlabel("F1 Score")
            axes[0, 0].set_ylabel("Frequency")
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)

            # CER Distribution
            cer_scores = [r["cer"] for r in best_results]
            axes[0, 1].hist(
                cer_scores, bins=30, alpha=0.7, color="lightcoral", edgecolor="black"
            )
            axes[0, 1].axvline(
                np.mean(cer_scores),
                color="red",
                linestyle="--",
                linewidth=2,
                label=f"Mean: {np.mean(cer_scores):.3f}",
            )
            axes[0, 1].set_title("Character Error Rate Distribution")
            axes[0, 1].set_xlabel("CER")
            axes[0, 1].set_ylabel("Frequency")
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)

            # Loss Distribution
            losses = [r["loss"] for r in best_results]
            axes[1, 0].hist(losses, bins=30, alpha=0.7, color="gold", edgecolor="black")
            axes[1, 0].axvline(
                np.mean(losses),
                color="red",
                linestyle="--",
                linewidth=2,
                label=f"Mean: {np.mean(losses):.4f}",
            )
            axes[1, 0].set_title("Loss Distribution")
            axes[1, 0].set_xlabel("Loss")
            axes[1, 0].set_ylabel("Frequency")
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

            # Character Accuracy Distribution
            char_accuracies = [r["char_accuracy"] for r in best_results]
            axes[1, 1].hist(
                char_accuracies,
                bins=30,
                alpha=0.7,
                color="lightgreen",
                edgecolor="black",
            )
            axes[1, 1].axvline(
                np.mean(char_accuracies),
                color="red",
                linestyle="--",
                linewidth=2,
                label=f"Mean: {np.mean(char_accuracies):.3f}",
            )
            axes[1, 1].set_title("Character Accuracy Distribution")
            axes[1, 1].set_xlabel("Character Accuracy")
            axes[1, 1].set_ylabel("Frequency")
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)

            plt.tight_layout()
            dist_plot_path = os.path.join(
                output_dir, f"distribution_plots_{timestamp}.png"
            )
            plt.savefig(dist_plot_path, dpi=300, bbox_inches="tight")
            plt.close()

        except Exception as e:
            logger.error(f"❌ Failed to create distribution plots: {e}")

    def run_quick_test(self, test_csv_path: str, num_samples: int = 100):
        """
        Run a quick test on a subset of data for debugging
        """
        logger.info(f"🚀 Running quick test on {num_samples} samples")

        # Create quick test directory
        quick_test_dir = "./quick_test_results"
        os.makedirs(quick_test_dir, exist_ok=True)

        # Run evaluation with sample limit
        report = self.evaluate_test_dataset(
            test_csv_path=test_csv_path,
            output_dir=quick_test_dir,
            sample_limit=num_samples,
        )

        # Print quick summary
        print("\n" + "=" * 80)
        print("🎯 QUICK TEST SUMMARY")
        print("=" * 80)

        if report["summary_statistics"]:
            best_prompt = report["best_prompt"]
            best_stats = report["summary_statistics"][best_prompt]

            print(f"📊 Best Prompt: '{best_prompt}'")
            print(f"📊 Samples Tested: {best_stats['total_samples']}")
            print(f"📊 Average F1 Score: {best_stats['avg_f1']:.4f}")
            print(f"📊 Exact Match Accuracy: {best_stats['accuracy']:.4f}")
            print(f"📊 Average CER: {best_stats['avg_cer']:.4f}")
            print(f"📊 Average Loss: {best_stats['avg_loss']:.6f}")
            print(f"📊 Average Inference Time: {best_stats['avg_inference_time']:.3f}s")

            print(f"\n🎯 Performance Rating:")
            if best_stats["accuracy"] > 0.9:
                print("🏆 EXCELLENT: >90% exact match accuracy!")
            elif best_stats["accuracy"] > 0.7:
                print("✅ GOOD: >70% exact match accuracy")
            elif best_stats["accuracy"] > 0.5:
                print("⚠️ FAIR: >50% exact match accuracy")
            else:
                print("❌ POOR: <50% exact match accuracy")

            print(f"\n📁 Results saved in: {quick_test_dir}")

        return report


def run_comprehensive_evaluation():
    """
    Main function to run comprehensive Phase 2 model evaluation
    """
    print("=" * 100)
    print("🧪 PHASE 2 MODEL COMPREHENSIVE EVALUATION")
    print("=" * 100)

    # Configuration
    CONFIG = {
        "lora_adapter_path": "/home/stackops/Document-OCR-Qwen/checkpoints_phase2_lora_2/best_lora_adapter",
        "checkpoint_path": "/home/stackops/Document-OCR-Qwen/checkpoints_phase2_lora_2/best_model.pt",
        "test_csv_path": "/home/stackops/Document-OCR-Qwen/data/output_2/dataset_split/test.csv",  # Path to your test.csv file
        "output_dir": "./comprehensive_test_results_2",
        "device": "auto",
        "quick_test": False,  # Set to True for quick testing
        "quick_test_samples": 200,  # Number of samples for quick test
    }

    # Display configuration
    print("📋 Configuration:")
    for key, value in CONFIG.items():
        print(f"   {key}: {value}")

    # Check required files
    print(f"\n🔍 Checking required files...")

    required_files = [
        CONFIG["test_csv_path"],
        CONFIG["checkpoint_path"],
        CONFIG["lora_adapter_path"],
    ]

    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
            print(f"❌ Missing: {file_path}")
        else:
            print(f"✅ Found: {file_path}")

    if missing_files:
        print(f"\n⚠️ Missing {len(missing_files)} required files:")
        for file_path in missing_files:
            print(f"   - {file_path}")

        # Check if test.csv is missing - create a sample
        if CONFIG["test_csv_path"] in missing_files:
            print(f"\n🎨 Creating sample test.csv for demonstration...")
            create_sample_test_csv(CONFIG["test_csv_path"])

    try:
        # Initialize tester
        print(f"\n🚀 Initializing Phase 2 Comprehensive Tester...")
        tester = Phase2ComprehensiveTester(
            lora_adapter_path=CONFIG["lora_adapter_path"],
            checkpoint_path=CONFIG["checkpoint_path"],
            device=CONFIG["device"],
        )

        # Run evaluation
        if CONFIG["quick_test"]:
            print(
                f"\n⚡ Running QUICK TEST on {CONFIG['quick_test_samples']} samples..."
            )
            report = tester.run_quick_test(
                test_csv_path=CONFIG["test_csv_path"],
                num_samples=CONFIG["quick_test_samples"],
            )
        else:
            print(f"\n🎯 Running FULL EVALUATION on entire test dataset...")
            report = tester.evaluate_test_dataset(
                test_csv_path=CONFIG["test_csv_path"], output_dir=CONFIG["output_dir"]
            )

        # Display final summary
        print(f"\n" + "=" * 100)
        print(f"🎉 EVALUATION COMPLETED SUCCESSFULLY!")
        print(f"=" * 100)

        if report and report["summary_statistics"]:
            print(f"📊 Total Samples Processed: {report['total_samples']}")
            print(f"📊 Prompts Tested: {report['prompts_tested']}")
            print(f"🏆 Best Performing Prompt: '{report['best_prompt']}'")

            best_stats = report["summary_statistics"][report["best_prompt"]]
            print(f"\n🎯 BEST PERFORMANCE METRICS:")
            print(
                f"   F1 Score: {best_stats['avg_f1']:.4f} ± {best_stats['std_f1']:.4f}"
            )
            print(f"   Exact Match Accuracy: {best_stats['accuracy']:.4f}")
            print(
                f"   Character Error Rate: {best_stats['avg_cer']:.4f} ± {best_stats['std_cer']:.4f}"
            )
            print(
                f"   Average Loss: {best_stats['avg_loss']:.6f} ± {best_stats['std_loss']:.6f}"
            )
            print(f"   Average Inference Time: {best_stats['avg_inference_time']:.3f}s")

            print(f"\n📁 Files Generated:")
            for file_type, file_path in report["files_generated"].items():
                print(f"   {file_type}: {file_path}")

        print(f"\n✅ All evaluation results have been saved!")
        print(
            f"🔍 Check the output directory for detailed analysis and visualizations."
        )

        return report

    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        import traceback

        traceback.print_exc()
        return None


def create_sample_test_csv(csv_path: str):
    """
    Create a sample test.csv file for demonstration purposes
    """
    try:
        # Create some dummy test data
        sample_data = [
            ["./sample_images/image1.png", "Tên hàng hóa"],
            ["./sample_images/image2.png", "Số lượng"],
            ["./sample_images/image3.png", "Đơn giá"],
            ["./sample_images/image4.png", "Thành tiền"],
            ["./sample_images/image5.png", "Thuế VAT"],
        ]

        # Create sample images directory
        os.makedirs("./sample_images", exist_ok=True)

        # Create dummy images
        from PIL import Image, ImageDraw, ImageFont

        for i, (image_path, text) in enumerate(sample_data):
            # Create a simple text image
            img = Image.new("RGB", (200, 50), color="white")
            draw = ImageDraw.Draw(img)

            try:
                # Try to use a default font
                font = ImageFont.load_default()
            except:
                font = None

            draw.text((10, 15), text, fill="black", font=font)
            img.save(image_path)

        # Write CSV file
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            for row in sample_data:
                writer.writerow(row)

        print(f"✅ Sample test.csv created with {len(sample_data)} entries")
        print(f"✅ Sample images created in ./sample_images/")

    except Exception as e:
        print(f"❌ Failed to create sample test.csv: {e}")


# Additional utility functions for analysis


def analyze_error_patterns(results: List[Dict]) -> Dict:
    """
    Analyze common error patterns in predictions
    """
    error_patterns = {
        "empty_predictions": 0,
        "length_mismatches": [],
        "common_prefixes": {},
        "character_substitutions": {},
    }

    for result in results:
        gt = result["ground_truth"]
        pred = result["predicted_text"]

        if not pred.strip():
            error_patterns["empty_predictions"] += 1
            continue

        # Length analysis
        len_diff = abs(len(gt) - len(pred))
        error_patterns["length_mismatches"].append(len_diff)

        # Common prefixes in wrong predictions
        if result["f1_score"] < 0.5:  # Poor predictions
            words = pred.split()
            if words:
                first_word = words[0].lower()
                error_patterns["common_prefixes"][first_word] = (
                    error_patterns["common_prefixes"].get(first_word, 0) + 1
                )

    return error_patterns


def generate_improvement_suggestions(
    summary_stats: Dict, error_patterns: Dict
) -> List[str]:
    """
    Generate suggestions for model improvement based on results
    """
    suggestions = []

    best_prompt = max(summary_stats.keys(), key=lambda p: summary_stats[p]["avg_f1"])
    best_stats = summary_stats[best_prompt]

    # Performance-based suggestions
    if best_stats["accuracy"] < 0.5:
        suggestions.append(
            "🔧 Low accuracy detected. Consider more training epochs or better data quality."
        )

    if best_stats["avg_cer"] > 0.3:
        suggestions.append(
            "📝 High CER suggests character-level errors. Review tokenization or add character-level augmentation."
        )

    if best_stats["avg_loss"] > 2.0:
        suggestions.append(
            "📉 High loss indicates poor convergence. Consider lower learning rate or gradient clipping."
        )

    # Error pattern suggestions
    if error_patterns["empty_predictions"] > 10:
        suggestions.append(
            "⚠️ Many empty predictions. Check image preprocessing and vision encoder."
        )

    if error_patterns["common_prefixes"]:
        top_prefix = max(error_patterns["common_prefixes"].items(), key=lambda x: x[1])
        suggestions.append(
            f"🔄 Common error prefix detected: '{top_prefix[0]}'. Review prompt engineering."
        )

    # Performance optimization
    if best_stats["avg_inference_time"] > 1.0:
        suggestions.append(
            "⚡ Slow inference time. Consider model quantization or smaller batch sizes."
        )

    return suggestions


if __name__ == "__main__":
    # Run comprehensive evaluation
    report = run_comprehensive_evaluation()
    import argparse

    # Parse arguments (với default values đã set sẵn)
    parser = argparse.ArgumentParser(
        description="Phase 2 Model Comprehensive Evaluation"
    )
    parser.add_argument(
        "--test_csv",
        type=str,
        default="/home/stackops/Document-OCR-Qwen/data/output_2/dataset_split/test.csv",
        help="Path to test.csv file",
    )
    parser.add_argument(
        "--lora_adapter",
        type=str,
        default="./checkpoints_phase2_lora/best_lora_adapter",
        help="Path to LoRA adapter",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="./checkpoints_phase2_lora/best_model.pt",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./test_results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--sample_limit",
        type=int,
        default=None,
        help="Limit number of samples (None for all)",
    )
    parser.add_argument(
        "--device", type=str, default="auto", help="Device to use (auto/cuda/cpu)"
    )

    args = parser.parse_args()

    # Validate test CSV exists
    if not os.path.exists(args.test_csv):
        logger.error(f"❌ Test CSV not found: {args.test_csv}")
        exit(1)

    # Create tester instance
    logger.info("🚀 Starting Phase 2 Model Evaluation")
    logger.info(f"📁 Test CSV: {args.test_csv}")
    logger.info(f"🔧 LoRA Adapter: {args.lora_adapter}")
    logger.info(f"💾 Checkpoint: {args.checkpoint}")
    logger.info(f"📊 Sample limit: ALL SAMPLES (complete evaluation)")

    tester = Phase2ComprehensiveTester(
        lora_adapter_path=args.lora_adapter,
        checkpoint_path=args.checkpoint,
        device=args.device,
    )

    # Run evaluation với toàn bộ samples
    results = tester.evaluate_test_dataset(
        test_csv_path=args.test_csv,
        output_dir=args.output_dir,
        sample_limit=None,  # None = test tất cả samples
    )

    logger.info("🎉 Evaluation completed successfully!")
    logger.info(f"📊 Results summary:")
    logger.info(f"   - Best prompt: {results['best_prompt']}")
    logger.info(f"   - Total samples evaluated: {results['total_samples']}")
    logger.info(f"   - Prompts tested: {results['prompts_tested']}")
    logger.info(f"   - Results saved in: {args.output_dir}")
    logger.info(f"   - MLflow experiment: VietnamInvoiceOCR_TwoPhase")

    # Print best performance summary
    best_stats = results["summary_statistics"][results["best_prompt"]]
    logger.info(f"🏆 Best Performance:")
    logger.info(f"   - Average F1 Score: {best_stats['avg_f1']:.4f}")
    logger.info(f"   - Exact Match Accuracy: {best_stats['accuracy']:.4f}")
    logger.info(f"   - Average CER: {best_stats['avg_cer']:.4f}")
    logger.info(f"   - Average Loss: {best_stats['avg_loss']:.6f}")

    if report:
        print(f"\n🎊 Evaluation completed successfully!")
        print(f"📊 Check the generated reports for detailed analysis.")
    else:
        print(f"\n❌ Evaluation failed. Please check the logs for details.")
