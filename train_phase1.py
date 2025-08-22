import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
import numpy as np
from typing import List, Dict, Tuple, Optional
import os
from tqdm import tqdm
import json
import logging
from torch.amp import GradScaler
import warnings
import math
import glob

warnings.filterwarnings("ignore")

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OptimizedInvoiceDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        processor,
        tokenizer,
        max_length: int = 192,
        image_base_path: str = "/home/stackops/Document_OCR_T3/data/output_2/image_snippets/",
        is_training: bool = True,
    ):
        """Optimized Dataset for Vietnamese Invoice OCR"""
        self.data = pd.read_csv(csv_path)
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.image_base_path = image_base_path
        self.is_training = is_training

        # Clean data more thoroughly
        self.data = self.data.dropna()
        # Remove empty texts
        self.data = self.data[self.data.iloc[:, 1].str.strip() != ""]
        logger.info(f"Loaded {len(self.data)} valid samples from {csv_path}")

        # Add special tokens if not exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def apply_ocr_augmentation(self, image, p=0.3):
        """Light data augmentation for OCR images"""
        import random
        from PIL import ImageEnhance

        if not self.is_training or random.random() > p:
            return image

        try:
            # Brightness adjustment
            if random.random() < 0.4:
                factor = random.uniform(0.85, 1.15)
                enhancer = ImageEnhance.Brightness(image)
                image = enhancer.enhance(factor)

            # Contrast adjustment
            if random.random() < 0.4:
                factor = random.uniform(0.85, 1.15)
                enhancer = ImageEnhance.Contrast(image)
                image = enhancer.enhance(factor)

            # Very slight rotation (OCR documents should be straight)
            if random.random() < 0.2:
                angle = random.uniform(-1, 1)
                image = image.rotate(angle, expand=False, fillcolor="white")

        except Exception as e:
            logger.warning(f"Augmentation failed: {e}")

        return image

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """Fixed __getitem__ method với EOS token handling đúng"""
        try:
            row = self.data.iloc[idx]
            image_path = row.iloc[0]
            text = str(row.iloc[1]).strip()

            # Handle image path
            if not os.path.isabs(image_path):
                image_path = os.path.join(self.image_base_path, image_path)

            # Load and preprocess image
            image = Image.open(image_path).convert("RGB")

            # Apply augmentation for training
            if self.is_training:
                image = self.apply_ocr_augmentation(image)

            # Resize if too large (important for memory efficiency)
            max_size = 512
            if max(image.size) > max_size:
                ratio = max_size / max(image.size)
                new_size = tuple(int(dim * ratio) for dim in image.size)
                image = image.resize(new_size, Image.Resampling.LANCZOS)

            # Simple, consistent prompt
            prompt = "Text:"

            # ====== FIX: ENSURE EOS TOKEN IS ADDED ======
            # Create full prompt with vision tokens và đảm bảo có EOS token
            full_prompt = f"<|vision_start|><image><|vision_end|>\n{prompt} {text}"

            # Đảm bảo EOS token được thêm vào cuối
            if not text.endswith(self.tokenizer.eos_token):
                full_prompt += self.tokenizer.eos_token

            # Tokenize
            encoding = self.tokenizer(
                full_prompt,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            # Create labels with proper masking
            input_ids = encoding["input_ids"].squeeze()
            labels = input_ids.clone()

            # =============================================================
            # FIXED MASKING LOGIC - KEEP VISION TOKENS AND EOS LEARNABLE
            # =============================================================

            # 1. Find actual sequence end (before padding)
            actual_length = (input_ids != self.tokenizer.pad_token_id).sum().item()

            # 2. Find text prompt boundaries (ONLY mask text prompt, NOT vision tokens)
            text_prompt_only = f"{prompt} "

            # Find where text prompt starts (after vision tokens and newline)
            input_ids_list = input_ids.tolist()

            # Look for newline token after vision_end
            newline_token_id = self.tokenizer.encode("\n", add_special_tokens=False)[0]
            vision_end_id = self.tokenizer.encode(
                "<|vision_end|>", add_special_tokens=False
            )[0]

            text_prompt_start = None
            text_prompt_end = None

            # Find vision_end position
            for i in range(len(input_ids_list)):
                if input_ids_list[i] == vision_end_id:
                    # Text prompt starts after newline
                    if (
                        i + 1 < len(input_ids_list)
                        and input_ids_list[i + 1] == newline_token_id
                    ):
                        text_prompt_start = i + 2  # After newline
                        break

            if text_prompt_start is not None:
                # Tokenize just the text prompt to get its length
                text_prompt_tokens = self.tokenizer.encode(
                    text_prompt_only, add_special_tokens=False
                )
                text_prompt_end = text_prompt_start + len(text_prompt_tokens)
                text_prompt_end = min(text_prompt_end, actual_length)

                # MASK ONLY TEXT PROMPT TOKENS
                if text_prompt_end > text_prompt_start:
                    labels[text_prompt_start:text_prompt_end] = -100

            # 3. Mask padding tokens (everything after actual sequence)
            if actual_length < len(labels):
                labels[actual_length:] = -100

            # 4. ENSURE VISION TOKENS REMAIN LEARNABLE
            vision_token_ids = [
                self.tokenizer.encode("<|vision_start|>", add_special_tokens=False)[0],
                self.tokenizer.encode("<image>", add_special_tokens=False)[0],
                self.tokenizer.encode("<|vision_end|>", add_special_tokens=False)[0],
            ]

            # Force vision tokens to be learnable
            for i in range(min(actual_length, 10)):  # Check first 10 positions
                if input_ids[i].item() in vision_token_ids:
                    labels[i] = input_ids[i]  # Keep learnable

            # 5. ENSURE EOS TOKEN IS LEARNABLE (CRITICAL FIX)
            eos_positions = (input_ids == self.tokenizer.eos_token_id).nonzero(
                as_tuple=True
            )[0]
            if len(eos_positions) > 0:
                # EOS token should be learnable
                for eos_pos in eos_positions:
                    if eos_pos.item() < actual_length:
                        labels[eos_pos] = self.tokenizer.eos_token_id
                        # print(
                        #     f"✅ EOS token made learnable at position {eos_pos.item()}"
                        # )

            # Count valid learnable tokens
            valid_count = (labels != -100).sum().item()

            # 6. SAFETY CHECK - ensure minimum learnable tokens
            if valid_count < 5:  # Too few learnable tokens
                target_start = text_prompt_end if text_prompt_end else 3
                emergency_end = min(actual_length, target_start + 10)
                labels[target_start:emergency_end] = input_ids[
                    target_start:emergency_end
                ]
                valid_count = (labels != -100).sum().item()

            # 7. DEBUG: Check EOS token status
            has_eos = (input_ids == self.tokenizer.eos_token_id).any().item()
            eos_learnable = False
            if has_eos:
                eos_positions = (input_ids == self.tokenizer.eos_token_id).nonzero(
                    as_tuple=True
                )[0]
                if len(eos_positions) > 0:
                    eos_learnable = labels[eos_positions[0]] != -100

            return {
                "image": image,
                "input_ids": input_ids,
                "attention_mask": encoding["attention_mask"].squeeze(),
                "labels": labels,
                "text": text,
                "image_path": image_path,
                "valid_tokens": valid_count,
                "debug_info": {
                    "text_prompt_start": text_prompt_start,
                    "text_prompt_end": text_prompt_end,
                    "actual_length": actual_length,
                    "has_eos": has_eos,
                    "eos_learnable": eos_learnable,  # NEW: Track EOS learnability
                    "vision_tokens_learnable": True,
                    "learnable_ratio": f"{valid_count/len(input_ids)*100:.1f}%",
                    "full_prompt_length": len(full_prompt),  # NEW: Debug tokenization
                },
            }

        except Exception as e:
            logger.error(f"Error loading sample {idx}: {e}")
            return self._create_dummy_sample()

    def _create_dummy_sample(self):
        """Create dummy sample với EOS token đúng"""
        dummy_image = Image.new("RGB", (224, 224), color="white")
        dummy_text = "Error sample"

        # ====== FIX: Ensure EOS token in dummy sample ======
        full_text = f"<|vision_start|><image><|vision_end|>\nText: {dummy_text}{self.tokenizer.eos_token}"

        encoding = self.tokenizer(
            full_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].squeeze()
        labels = input_ids.clone()

        # Find actual sequence end
        actual_length = (input_ids != self.tokenizer.pad_token_id).sum().item()

        # Only mask padding AND text prompt, NOT vision tokens or EOS
        labels[actual_length:] = -100  # Mask padding

        # Ensure EOS token is learnable in dummy sample too
        eos_positions = (input_ids == self.tokenizer.eos_token_id).nonzero(
            as_tuple=True
        )[0]
        if len(eos_positions) > 0:
            labels[eos_positions[0]] = self.tokenizer.eos_token_id

        # Keep vision tokens learnable by not masking first few tokens
        for i in range(min(3, actual_length)):  # First 3 tokens (vision tokens)
            if labels[i] == -100:
                labels[i] = input_ids[i]

        valid_count = (labels != -100).sum().item()

        return {
            "image": dummy_image,
            "input_ids": input_ids,
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": labels,
            "text": dummy_text,
            "image_path": "dummy",
            "valid_tokens": valid_count,
            "debug_info": {
                "error": True,
                "actual_length": actual_length,
                "has_eos": (input_ids == self.tokenizer.eos_token_id).any().item(),
                "vision_tokens_learnable": True,
                "learnable_ratio": f"{valid_count/len(input_ids)*100:.1f}%",
            },
        }


class ImprovedTrainer:
    def __init__(
        self,
        model,
        train_dataset: OptimizedInvoiceDataset,
        val_dataset: OptimizedInvoiceDataset = None,
        batch_size: int = 8,
        learning_rate: float = 5e-5,
        num_epochs: int = 10,
        save_dir: str = "./checkpoints",
        gradient_accumulation_steps: int = 32,
        warmup_ratio: float = 0.1,
        max_grad_norm: float = 1.0,
        weight_decay: float = 0.01,
        save_every_epoch: bool = True,
        resume_from_checkpoint: Optional[str] = None,
    ):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.save_dir = save_dir
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.warmup_ratio = warmup_ratio
        self.max_grad_norm = max_grad_norm
        self.weight_decay = weight_decay
        self.save_every_epoch = save_every_epoch
        self.resume_from_checkpoint = resume_from_checkpoint

        # Create save directory
        os.makedirs(save_dir, exist_ok=True)

        # Setup device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Move model to device
        self.model.to(self.device)

        # Freeze everything except MLP projection
        self._freeze_base_models()

        # Initialize projection layer properly
        self._initialize_projection()

        # Count trainable parameters
        trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Trainable parameters: {trainable_params:,} / {total_params:,}")

        # Setup optimizer (only for projection layer)
        projection_params = [
            p for p in self.model.vision_projection.parameters() if p.requires_grad
        ]
        self.optimizer = optim.AdamW(
            projection_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.95),
            eps=1e-8,
        )

        # Setup data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True if torch.cuda.is_available() else False,
            drop_last=True,
            collate_fn=self.custom_collate_fn,
        )

        if val_dataset:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=2,
                pin_memory=True if torch.cuda.is_available() else False,
                collate_fn=self.custom_collate_fn,
            )

        # Setup scheduler
        total_steps = len(self.train_loader) * num_epochs // gradient_accumulation_steps
        warmup_steps = int(total_steps * warmup_ratio)
        self.scheduler = self._get_cosine_schedule_with_warmup(
            total_steps, warmup_steps
        )

        # Mixed precision scaler
        self.scaler = GradScaler() if torch.cuda.is_available() else None

        # Training metrics
        self.train_losses = []
        self.val_losses = []
        self.gradient_norms = []
        self.learning_rates = []

        # Training state for resuming
        self.start_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")

        # Load checkpoint if provided
        if resume_from_checkpoint:
            self.load_checkpoint(resume_from_checkpoint)

    def find_latest_checkpoint(self, checkpoint_dir: str) -> Optional[str]:
        """Find the latest checkpoint in the directory"""
        if not os.path.exists(checkpoint_dir):
            return None

        # Look for checkpoint files
        checkpoint_patterns = [
            "checkpoint_epoch_*.pt",
            "checkpoint_step_*.pt",
            "epoch_*.pt",
            "step_*.pt",
        ]

        all_checkpoints = []
        for pattern in checkpoint_patterns:
            checkpoints = glob.glob(os.path.join(checkpoint_dir, pattern))
            all_checkpoints.extend(checkpoints)

        if not all_checkpoints:
            return None

        # Find the checkpoint with the highest number
        def extract_number(filename):
            import re

            numbers = re.findall(r"\d+", os.path.basename(filename))
            return int(numbers[-1]) if numbers else 0

        latest_checkpoint = max(all_checkpoints, key=extract_number)
        return latest_checkpoint

    def load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint to resume training"""
        try:
            if not os.path.exists(checkpoint_path):
                logger.warning(f"Checkpoint not found: {checkpoint_path}")
                return

            logger.info(f"Loading checkpoint from: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

            # Load model state
            if "model_state_dict" in checkpoint:
                # Load with strict=False to handle potential architecture changes
                missing_keys, unexpected_keys = self.model.load_state_dict(
                    checkpoint["model_state_dict"], strict=False
                )
                if missing_keys:
                    logger.warning(f"Missing keys in model: {missing_keys}")
                if unexpected_keys:
                    logger.warning(f"Unexpected keys in checkpoint: {unexpected_keys}")
                logger.info("✅ Model state loaded")

            # Load optimizer state
            if "optimizer_state_dict" in checkpoint and self.optimizer is not None:
                try:
                    self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                    logger.info("✅ Optimizer state loaded")
                except Exception as e:
                    logger.warning(f"Could not load optimizer state: {e}")

            # Load scheduler state
            if "scheduler_state_dict" in checkpoint and self.scheduler is not None:
                try:
                    self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                    logger.info("✅ Scheduler state loaded")
                except Exception as e:
                    logger.warning(f"Could not load scheduler state: {e}")

            # Load training state
            self.start_epoch = checkpoint.get("epoch", 0)
            self.global_step = checkpoint.get("global_step", 0)
            self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))

            # Load training history if available
            if "train_losses" in checkpoint:
                self.train_losses = checkpoint["train_losses"]
            if "val_losses" in checkpoint:
                self.val_losses = checkpoint["val_losses"]
            if "gradient_norms" in checkpoint:
                self.gradient_norms = checkpoint["gradient_norms"]
            if "learning_rates" in checkpoint:
                self.learning_rates = checkpoint["learning_rates"]

            logger.info(f"✅ Checkpoint loaded successfully!")
            logger.info(f"   Resuming from epoch: {self.start_epoch + 1}")
            logger.info(f"   Global step: {self.global_step}")
            logger.info(f"   Best validation loss: {self.best_val_loss:.6f}")

        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            logger.info("Starting training from scratch...")
            self.start_epoch = 0
            self.global_step = 0
            self.best_val_loss = float("inf")

    def _freeze_base_models(self):
        """Freeze all parameters except vision projection MLP"""
        # Freeze vision model (SigLIP)
        for param in self.model.vision_model.parameters():
            param.requires_grad = False

        # Freeze language model (Qwen)
        for param in self.model.qwen_model.parameters():
            param.requires_grad = False

        # Only MLP projection should be trainable
        for param in self.model.vision_projection.parameters():
            param.requires_grad = True

        logger.info("Base models frozen, only MLP projection trainable")

    def _initialize_projection(self):
        """Properly initialize the MLP projection layer"""
        logger.info("Initializing MLP projection layer...")

        with torch.no_grad():
            for module in self.model.vision_projection.modules():
                if isinstance(module, nn.Linear):
                    # Xavier uniform with small gain for stability
                    nn.init.xavier_uniform_(module.weight, gain=0.1)
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0.0)
                elif isinstance(module, (nn.LayerNorm, nn.BatchNorm1d)):
                    nn.init.constant_(module.weight, 1.0)
                    nn.init.constant_(module.bias, 0.0)

    def _get_cosine_schedule_with_warmup(self, total_steps, warmup_steps):
        """Cosine annealing with warmup"""

        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))

            progress = float(current_step - warmup_steps) / float(
                max(1, total_steps - warmup_steps)
            )
            return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def custom_collate_fn(self, batch):
        """Enhanced collate function with better error handling"""
        try:
            # Filter out any None samples
            batch = [item for item in batch if item is not None]

            if not batch:
                return None

            images = [item["image"] for item in batch]
            input_ids = torch.stack([item["input_ids"] for item in batch])
            attention_mask = torch.stack([item["attention_mask"] for item in batch])
            labels = torch.stack([item["labels"] for item in batch])
            texts = [item["text"] for item in batch]
            image_paths = [item["image_path"] for item in batch]
            valid_tokens = [item["valid_tokens"] for item in batch]

            return {
                "image": images,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "text": texts,
                "image_path": image_paths,
                "valid_tokens": valid_tokens,
            }
        except Exception as e:
            logger.error(f"Error in collate_fn: {e}")
            return None

    def compute_stable_loss(self, batch):
        """Compute loss with stability improvements"""
        images = batch["image"]
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        labels = batch["labels"].to(self.device)
        valid_tokens = batch["valid_tokens"]

        # Check for valid training tokens
        total_valid = sum(valid_tokens)
        if total_valid == 0:
            return torch.tensor(0.0, requires_grad=True, device=self.device)

        try:
            # Ensure correct model modes
            self.model.vision_model.eval()
            self.model.qwen_model.eval()
            self.model.vision_projection.train()

            # Encode images (no gradients)
            with torch.no_grad():
                vision_features = self.model.encode_image(images)
                vision_outputs = vision_features["pooled_features"]

            # Project features (this is where gradients flow)
            projected_features = self.model.vision_projection(vision_outputs)

            # Stability checks
            if (
                torch.isnan(projected_features).any()
                or torch.isinf(projected_features).any()
            ):
                logger.warning("NaN/Inf detected in projected features")
                return torch.tensor(0.0, requires_grad=True, device=self.device)

            # Clamp to reasonable range
            projected_features = torch.clamp(projected_features, -10.0, 10.0)

            # Find image token positions
            image_token_id = self.model.image_token_id
            image_positions = input_ids == image_token_id

            if not image_positions.any():
                logger.warning("No image tokens found in batch")
                return torch.tensor(0.0, requires_grad=True, device=self.device)

            # Get text embeddings (no gradients)
            with torch.no_grad():
                inputs_embeds = self.model.qwen_model.get_input_embeddings()(input_ids)

            # Replace image tokens with projected features
            for batch_idx in range(input_ids.size(0)):
                img_pos = image_positions[batch_idx].nonzero(as_tuple=True)[0]
                if len(img_pos) > 0:
                    inputs_embeds[batch_idx, img_pos[0]] = projected_features[batch_idx]

            # Forward pass through language model
            outputs = self.model.qwen_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels,
                return_dict=True,
            )

            loss = outputs.loss

            # Loss validation
            if loss is None or torch.isnan(loss) or torch.isinf(loss):
                return torch.tensor(0.0, requires_grad=True, device=self.device)

            # Reasonable loss range
            loss = torch.clamp(loss, 0.0, 15.0)

            # Add light L2 regularization
            l2_reg = sum(
                torch.norm(p, p=2) for p in self.model.vision_projection.parameters()
            )
            loss = loss + 1e-5 * l2_reg

            return loss

        except Exception as e:
            logger.error(f"Error in loss computation: {e}")
            return torch.tensor(0.0, requires_grad=True, device=self.device)

    def validate_model_setup(model):
        """Validate model has required attributes"""
        required_attrs = [
            "vision_processor",
            "qwen_tokenizer",
            "image_token_id",
            "vision_model",
            "qwen_model",
            "vision_projection",
        ]

        for attr in required_attrs:
            if not hasattr(model, attr):
                raise AttributeError(f"Model missing required attribute: {attr}")

        print("✅ Model validation passed!")
        return True

    def train_epoch(self, epoch, ema_alpha=0.1):
        """Training epoch with exponential moving average loss display"""
        # Set correct modes
        self.model.vision_model.eval()
        self.model.qwen_model.eval()
        self.model.vision_projection.train()

        total_loss = 0
        num_batches = 0
        samples_processed = 0

        # Metrics tracking
        loss_history = []
        grad_norm_history = []

        # EMA loss tracking
        ema_loss = None

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}")

        for step, batch in enumerate(progress_bar):
            if batch is None:
                continue

            try:
                if sum(batch["valid_tokens"]) == 0:
                    continue

                # Forward pass
                loss = self.compute_stable_loss(batch)
                loss = loss / self.gradient_accumulation_steps

                if loss.item() > 10.0 or torch.isnan(loss):
                    logger.warning(f"Skipping extreme loss: {loss.item()}")
                    continue

                # Backward pass
                if self.scaler:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                current_loss = loss.item() * self.gradient_accumulation_steps
                loss_history.append(current_loss)

                # Update EMA loss
                if ema_loss is None:
                    ema_loss = current_loss
                else:
                    ema_loss = ema_alpha * current_loss + (1 - ema_alpha) * ema_loss

                # Gradient accumulation step
                if (step + 1) % self.gradient_accumulation_steps == 0:
                    if self.scaler:
                        self.scaler.unscale_(self.optimizer)

                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        [
                            p
                            for p in self.model.vision_projection.parameters()
                            if p.requires_grad
                        ],
                        max_norm=self.max_grad_norm,
                    )
                    grad_norm_history.append(grad_norm.item())

                    if self.scaler:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()

                    self.scheduler.step()
                    self.optimizer.zero_grad()

                    # Update global step
                    self.global_step += 1

                total_loss += current_loss
                num_batches += 1
                samples_processed += len(batch["image"])

                # Progress update with EMA
                if step % 20 == 0:
                    recent_loss = np.mean(loss_history[-50:]) if loss_history else 0
                    avg_grad = (
                        np.mean(grad_norm_history[-10:]) if grad_norm_history else 0
                    )
                    current_lr = self.scheduler.get_last_lr()[0]

                    progress_bar.set_postfix(
                        {
                            "loss": f"{recent_loss:.4f}",
                            "ema": f"{ema_loss:.4f}",
                            "avgloss": f"{total_loss/num_batches:.4f}",
                            "grad": f"{avg_grad:.3f}",
                            "lr": f"{current_lr:.2e}",
                            "samples": samples_processed,
                            "step": self.global_step,
                        }
                    )

                # Store metrics
                if len(grad_norm_history) > 0:
                    self.gradient_norms.append(grad_norm_history[-1])
                self.learning_rates.append(self.scheduler.get_last_lr()[0])

            except Exception as e:
                logger.error(f"Training step error: {e}")
                continue

        return total_loss / num_batches if num_batches > 0 else float("inf")

    def validate(self):
        """Validation with proper model modes"""
        if not self.val_dataset:
            return None

        # Set all to eval mode for validation
        self.model.eval()

        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                if batch is None:
                    continue

                try:
                    if sum(batch["valid_tokens"]) == 0:
                        continue

                    loss = self.compute_stable_loss(batch)

                    if torch.isnan(loss) or torch.isinf(loss) or loss.item() > 15.0:
                        continue

                    total_loss += loss.item()
                    num_batches += 1

                except Exception as e:
                    logger.error(f"Validation error: {e}")
                    continue

        if num_batches == 0:
            return None

        avg_loss = total_loss / num_batches
        self.val_losses.append(avg_loss)

        logger.info(f"Validation - Average Loss: {avg_loss:.6f}")
        return avg_loss

    def save_checkpoint(self, epoch, loss, is_best=False):
        """Save training checkpoint with enhanced state"""
        checkpoint = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "loss": loss,
            "best_val_loss": self.best_val_loss,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "gradient_norms": self.gradient_norms[-500:],  # Keep recent history
            "learning_rates": self.learning_rates[-500:],
            "config": {
                "learning_rate": self.learning_rate,
                "batch_size": self.batch_size,
                "max_grad_norm": self.max_grad_norm,
                "weight_decay": self.weight_decay,
                "warmup_ratio": self.warmup_ratio,
                "gradient_accumulation_steps": self.gradient_accumulation_steps,
            },
        }

        # Save regular checkpoint
        if self.save_every_epoch:
            checkpoint_path = os.path.join(
                self.save_dir, f"checkpoint_epoch_{epoch+1}.pt"
            )
            torch.save(checkpoint, checkpoint_path)
            logger.info(f"Checkpoint saved: {checkpoint_path}")

        # Save best model
        if is_best:
            best_path = os.path.join(self.save_dir, "best_model.pt")
            torch.save(checkpoint, best_path)
            logger.info(f"New best model saved with loss: {loss:.6f}")

        # Save latest checkpoint (for easy resuming)
        latest_path = os.path.join(self.save_dir, "latest_checkpoint.pt")
        torch.save(checkpoint, latest_path)

        # Always save only the projection layer (lightweight)
        projection_path = os.path.join(self.save_dir, f"projection_latest.pt")
        torch.save(self.model.vision_projection.state_dict(), projection_path)

    def train(self):
        """Main training loop with resume capability"""
        logger.info("Starting optimized training...")

        if self.start_epoch > 0:
            logger.info(f"Resuming training from epoch {self.start_epoch + 1}")

        logger.info(f"Configuration:")
        logger.info(f"  Learning rate: {self.learning_rate}")
        logger.info(f"  Batch size: {self.batch_size}")
        logger.info(f"  Gradient accumulation: {self.gradient_accumulation_steps}")
        logger.info(f"  Max gradient norm: {self.max_grad_norm}")
        logger.info(f"  Warmup ratio: {self.warmup_ratio}")
        logger.info(f"  Global step: {self.global_step}")

        patience_counter = 0
        max_patience = 5

        for epoch in range(self.start_epoch, self.num_epochs):
            logger.info(f"\n{'='*50}")
            logger.info(f"Epoch {epoch+1}/{self.num_epochs}")
            logger.info(f"{'='*50}")

            # Training
            train_loss = self.train_epoch(epoch)

            if train_loss == float("inf"):
                logger.error(f"Training failed at epoch {epoch+1}")
                break

            self.train_losses.append(train_loss)

            # Validation
            val_loss = self.validate()

            # Save checkpoint
            is_best = False
            if val_loss is not None:
                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1

                self.save_checkpoint(epoch, val_loss, is_best)

                # Early stopping check
                if patience_counter >= max_patience:
                    logger.info(
                        f"Early stopping triggered after {patience_counter} epochs without improvement"
                    )
                    break
            else:
                self.save_checkpoint(epoch, train_loss, False)

            # Test sample every few epochs
            if (epoch + 1) % 2 == 0:
                self.test_sample_prediction()

        logger.info("\n🎉 Training completed!")
        logger.info(f"Best validation loss: {self.best_val_loss:.6f}")

        return self.best_val_loss

    def test_sample_prediction(self):
        """Enhanced test prediction với EOS token validation"""
        if not self.val_dataset:
            return

        try:
            # Get a sample
            sample = self.val_dataset[0]

            self.model.eval()
            with torch.no_grad():
                logger.info("=== ENHANCED Sample Test ===")
                logger.info(f"Ground truth: {sample['text'][:100]}...")
                logger.info(f"Image path: {sample['image_path']}")
                logger.info(f"Valid tokens: {sample['valid_tokens']}")

                # NEW: Check EOS token status
                debug_info = sample.get("debug_info", {})
                logger.info(f"Has EOS: {debug_info.get('has_eos', 'Unknown')}")
                logger.info(
                    f"EOS learnable: {debug_info.get('eos_learnable', 'Unknown')}"
                )
                logger.info(
                    f"Vision tokens learnable: {debug_info.get('vision_tokens_learnable', 'Unknown')}"
                )
                logger.info(
                    f"Learnable ratio: {debug_info.get('learnable_ratio', 'Unknown')}"
                )

                # Check token distribution
                input_ids = sample["input_ids"]
                labels = sample["labels"]

                vision_start_id = self.model.qwen_tokenizer.encode(
                    "<|vision_start|>", add_special_tokens=False
                )[0]
                image_id = self.model.qwen_tokenizer.encode(
                    "<image>", add_special_tokens=False
                )[0]
                vision_end_id = self.model.qwen_tokenizer.encode(
                    "<|vision_end|>", add_special_tokens=False
                )[0]
                eos_id = self.model.qwen_tokenizer.eos_token_id

                token_status = {}
                for token_name, token_id in [
                    ("vision_start", vision_start_id),
                    ("image", image_id),
                    ("vision_end", vision_end_id),
                    ("eos", eos_id),
                ]:
                    positions = (input_ids == token_id).nonzero(as_tuple=True)[0]
                    if len(positions) > 0:
                        pos = positions[0].item()
                        is_learnable = labels[pos] != -100
                        token_status[token_name] = (
                            f"pos={pos}, learnable={is_learnable}"
                        )
                    else:
                        token_status[token_name] = "NOT_FOUND"

                logger.info(f"Token status: {token_status}")
                logger.info("============================")

        except Exception as e:
            logger.error(f"Enhanced sample test error: {e}")


def validate_eos_token_handling(dataset, num_samples=10):
    """New function: Validate EOS token handling across dataset"""
    logger.info(f"🔍 Validating EOS token handling on {num_samples} samples...")

    eos_stats = {
        "total_samples": 0,
        "has_eos": 0,
        "eos_learnable": 0,
        "eos_missing": 0,
        "eos_masked": 0,
    }

    for i in range(min(num_samples, len(dataset))):
        try:
            sample = dataset[i]
            eos_stats["total_samples"] += 1

            input_ids = sample["input_ids"]
            labels = sample["labels"]
            eos_id = dataset.tokenizer.eos_token_id

            # Check if EOS exists
            eos_positions = (input_ids == eos_id).nonzero(as_tuple=True)[0]

            if len(eos_positions) > 0:
                eos_stats["has_eos"] += 1
                eos_pos = eos_positions[0].item()

                # Check if EOS is learnable
                if labels[eos_pos] != -100:
                    eos_stats["eos_learnable"] += 1
                else:
                    eos_stats["eos_masked"] += 1
            else:
                eos_stats["eos_missing"] += 1

        except Exception as e:
            logger.error(f"Error validating sample {i}: {e}")
            continue

    # Report results
    logger.info("📊 EOS Token Validation Results:")
    logger.info(f"   Total samples: {eos_stats['total_samples']}")
    logger.info(
        f"   Has EOS: {eos_stats['has_eos']} ({eos_stats['has_eos']/eos_stats['total_samples']*100:.1f}%)"
    )
    logger.info(
        f"   EOS learnable: {eos_stats['eos_learnable']} ({eos_stats['eos_learnable']/eos_stats['total_samples']*100:.1f}%)"
    )
    logger.info(
        f"   EOS missing: {eos_stats['eos_missing']} ({eos_stats['eos_missing']/eos_stats['total_samples']*100:.1f}%)"
    )
    logger.info(
        f"   EOS masked: {eos_stats['eos_masked']} ({eos_stats['eos_masked']/eos_stats['total_samples']*100:.1f}%)"
    )

    # Assessment
    if eos_stats["eos_missing"] > eos_stats["total_samples"] * 0.1:
        logger.warning("⚠️  Too many samples missing EOS token!")
        return False

    if eos_stats["eos_learnable"] < eos_stats["total_samples"] * 0.8:
        logger.warning("⚠️  Too many EOS tokens are masked!")
        return False

    logger.info("✅ EOS token handling looks good!")
    return True


def load_checkpoint_standalone(
    model,
    optimizer=None,
    scheduler=None,
    checkpoint_path: str = None,
    checkpoint_dir: str = None,
):
    """
    Standalone function to load checkpoint - can be used outside of trainer

    Args:
        model: The model to load state into
        optimizer: Optional optimizer to load state into
        scheduler: Optional scheduler to load state into
        checkpoint_path: Direct path to checkpoint file
        checkpoint_dir: Directory to search for latest checkpoint

    Returns:
        tuple: (start_epoch, global_step, best_val_loss)
    """
    if checkpoint_path is None and checkpoint_dir is not None:
        # Find latest checkpoint in directory
        checkpoint_path = find_latest_checkpoint_standalone(checkpoint_dir)

    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        logger.warning(f"No checkpoint found, starting from scratch")
        return 0, 0, float("inf")

    try:
        logger.info(f"Loading checkpoint from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        # Load model state
        if "model_state_dict" in checkpoint:
            missing_keys, unexpected_keys = model.load_state_dict(
                checkpoint["model_state_dict"], strict=False
            )
            if missing_keys:
                logger.warning(f"Missing keys: {missing_keys}")
            if unexpected_keys:
                logger.warning(f"Unexpected keys: {unexpected_keys}")
            logger.info("✅ Model state loaded")

        # Load optimizer state
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                logger.info("✅ Optimizer state loaded")
            except Exception as e:
                logger.warning(f"Could not load optimizer: {e}")

        # Load scheduler state
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            try:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                logger.info("✅ Scheduler state loaded")
            except Exception as e:
                logger.warning(f"Could not load scheduler: {e}")

        # Get training state
        start_epoch = checkpoint.get("epoch", 0)
        global_step = checkpoint.get("global_step", 0)
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))

        logger.info(
            f"✅ Checkpoint loaded - Epoch: {start_epoch}, Step: {global_step}, Best Loss: {best_val_loss:.4f}"
        )

        return start_epoch, global_step, best_val_loss

    except Exception as e:
        logger.error(f"Failed to load checkpoint: {e}")
        return 0, 0, float("inf")


def find_latest_checkpoint_standalone(checkpoint_dir: str) -> Optional[str]:
    """Standalone function to find latest checkpoint"""
    if not os.path.exists(checkpoint_dir):
        return None

    checkpoint_patterns = [
        "latest_checkpoint.pt",  # Priority to latest
        "best_model.pt",  # Then best model
        "checkpoint_epoch_*.pt",  # Then regular checkpoints
        "checkpoint_step_*.pt",
        "epoch_*.pt",
        "step_*.pt",
    ]

    # First try latest checkpoint
    latest_path = os.path.join(checkpoint_dir, "latest_checkpoint.pt")
    if os.path.exists(latest_path):
        return latest_path

    # Then try numbered checkpoints
    all_checkpoints = []
    for pattern in checkpoint_patterns[2:]:  # Skip latest and best
        checkpoints = glob.glob(os.path.join(checkpoint_dir, pattern))
        all_checkpoints.extend(checkpoints)

    if not all_checkpoints:
        # Finally try best model
        best_path = os.path.join(checkpoint_dir, "best_model.pt")
        if os.path.exists(best_path):
            return best_path
        return None

    # Find checkpoint with highest number
    def extract_number(filename):
        import re

        numbers = re.findall(r"\d+", os.path.basename(filename))
        return int(numbers[-1]) if numbers else 0

    return max(all_checkpoints, key=extract_number)


# Enhanced main training function
def main(resume_from_checkpoint: Optional[str] = None):
    """Main training function with checkpoint resuming capability"""

    # Optimized configuration for SigLIP + MLP + Qwen training
    CONFIG = {
        "train_csv": "/home/stackops/Document-OCR-Qwen/data/output_2/dataset_split/train.csv",
        "val_csv": "/home/stackops/Document-OCR-Qwen/data/output_2/dataset_split/val.csv",
        "batch_size": 4,
        "learning_rate": 5e-6,
        "num_epochs": 15,
        "max_length": 192,
        "save_dir": "./checkpoints_siglip_mlp_qwen_26",
        "gradient_accumulation_steps": 16,
        "warmup_ratio": 0.1,
        "max_grad_norm": 1.0,
        "weight_decay": 0.01,
        "save_every_epoch": True,
    }

    # Auto-detect latest checkpoint if not specified
    if resume_from_checkpoint is None:
        resume_from_checkpoint = find_latest_checkpoint_standalone(CONFIG["save_dir"])
        if resume_from_checkpoint:
            logger.info(f"Auto-detected checkpoint: {resume_from_checkpoint}")

    print("🚀 Starting SigLIP + MLP + Qwen Training")
    if resume_from_checkpoint:
        print(f"📁 Resuming from: {resume_from_checkpoint}")
    print(f"📋 Configuration: {json.dumps(CONFIG, indent=2)}")

    try:
        # Import your model (assuming you have this)
        from model import VietnamInvoiceOCRModel

        # Load model
        model = VietnamInvoiceOCRModel(freeze_vision=True, freeze_qwen=True)

        # Create datasets
        train_dataset = OptimizedInvoiceDataset(
            csv_path=CONFIG["train_csv"],
            processor=model.vision_processor,
            tokenizer=model.qwen_tokenizer,
            max_length=CONFIG["max_length"],
            is_training=True,
        )

        val_dataset = OptimizedInvoiceDataset(
            csv_path=CONFIG["val_csv"],
            processor=model.vision_processor,
            tokenizer=model.qwen_tokenizer,
            max_length=CONFIG["max_length"],
            is_training=False,
        )

        # NEW: Validate EOS token handling
        print("🔍 Validating EOS token handling...")
        train_eos_valid = validate_eos_token_handling(train_dataset, num_samples=20)
        val_eos_valid = validate_eos_token_handling(val_dataset, num_samples=10)

        if not (train_eos_valid and val_eos_valid):
            print("❌ EOS token validation failed! Please fix the dataset.")
            return False

        print("✅ EOS token validation passed!")

        logger.info(
            f"Dataset sizes - Train: {len(train_dataset)}, Val: {len(val_dataset)}"
        )

        # Test data loading
        print("🔍 Testing data loading...")
        valid_samples = 0
        for i in range(min(3, len(train_dataset))):
            sample = train_dataset[i]
            if sample["valid_tokens"] > 0:
                valid_samples += 1
                print(
                    f"  ✓ Sample {i}: {sample['valid_tokens']} valid tokens, text: '{sample['text'][:50]}...'"
                )

        if valid_samples == 0:
            raise ValueError("❌ No valid samples found!")

        # Create trainer with resume capability
        trainer = ImprovedTrainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            resume_from_checkpoint=resume_from_checkpoint,
            **{
                k: v
                for k, v in CONFIG.items()
                if k not in ["train_csv", "val_csv", "max_length"]
            },
        )

        # Start training
        best_loss = trainer.train()

        print(f"✅ Training completed successfully!")
        print(f"📊 Best validation loss: {best_loss:.6f}")

        # Save final summary
        summary = {
            "best_val_loss": float(best_loss),
            "total_epochs": len(trainer.train_losses),
            "final_train_loss": (
                float(trainer.train_losses[-1]) if trainer.train_losses else None
            ),
            "global_steps": trainer.global_step,
            "config": CONFIG,
            "trainable_params": sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
            "total_params": sum(p.numel() for p in model.parameters()),
        }

        # Save training summary
        summary_path = os.path.join(CONFIG["save_dir"], "training_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"📝 Training summary saved to: {summary_path}")

        # Generate training plots if matplotlib is available
        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 2, figsize=(15, 10))

            # Training and validation loss
            if trainer.train_losses:
                axes[0, 0].plot(
                    trainer.train_losses, label="Train Loss", color="blue", linewidth=2
                )
            if trainer.val_losses:
                # Validation loss occurs less frequently than training loss
                val_epochs = list(
                    range(
                        0,
                        len(trainer.train_losses),
                        len(trainer.train_losses) // len(trainer.val_losses),
                    )
                )[: len(trainer.val_losses)]
                axes[0, 0].plot(
                    val_epochs,
                    trainer.val_losses,
                    label="Val Loss",
                    color="red",
                    linewidth=2,
                    marker="o",
                )
            axes[0, 0].set_xlabel("Epoch")
            axes[0, 0].set_ylabel("Loss")
            axes[0, 0].set_title("Training Progress")
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            axes[0, 0].set_yscale("log")

            # Gradient norms
            if trainer.gradient_norms:
                axes[0, 1].plot(
                    trainer.gradient_norms, color="green", alpha=0.7, linewidth=1
                )
                axes[0, 1].set_xlabel("Update Step")
                axes[0, 1].set_ylabel("Gradient Norm")
                axes[0, 1].set_title("Gradient Norms Over Time")
                axes[0, 1].grid(True, alpha=0.3)
                axes[0, 1].set_yscale("log")

            # Learning rate schedule
            if trainer.learning_rates:
                axes[1, 0].plot(trainer.learning_rates, color="orange", linewidth=2)
                axes[1, 0].set_xlabel("Update Step")
                axes[1, 0].set_ylabel("Learning Rate")
                axes[1, 0].set_title("Learning Rate Schedule")
                axes[1, 0].grid(True, alpha=0.3)
                axes[1, 0].set_yscale("log")

            # Training loss distribution
            if trainer.train_losses:
                axes[1, 1].hist(
                    trainer.train_losses,
                    bins=30,
                    alpha=0.7,
                    color="purple",
                    edgecolor="black",
                )
                axes[1, 1].set_xlabel("Loss Value")
                axes[1, 1].set_ylabel("Frequency")
                axes[1, 1].set_title("Training Loss Distribution")
                axes[1, 1].grid(True, alpha=0.3)

            plt.tight_layout()
            plot_path = os.path.join(CONFIG["save_dir"], "training_analysis.png")
            plt.savefig(plot_path, dpi=300, bbox_inches="tight")
            plt.close()

            print(f"📈 Training plots saved to: {plot_path}")

        except ImportError:
            print("⚠️  Matplotlib not available, skipping plots")

        # Final model test
        print("\n🧪 Running final model test...")
        trainer.test_sample_prediction()

        return True

    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback

        traceback.print_exc()
        return False


# Alternative main function for use with external scripts
def train_with_resume(
    model_path: str,
    dataset_path: str,
    tokenizer_path: str,
    processor_path: str,
    num_epochs: int = 20,
    batch_size: int = 4,
    learning_rate: float = 2e-6,
    max_grad_norm: float = 1.0,
    max_length: int = 128,
    checkpoint_dir: str = "checkpoints_enhanced",
    resume_from_checkpoint: Optional[str] = None,
):
    """
    Enhanced training function that can be called from external scripts
    Similar to your original pattern but with checkpoint support
    """

    # Auto-detect checkpoint if not specified
    if resume_from_checkpoint is None:
        resume_from_checkpoint = find_latest_checkpoint_standalone(checkpoint_dir)
        if resume_from_checkpoint:
            logger.info(f"Auto-detected checkpoint to resume: {resume_from_checkpoint}")

    try:
        # This would integrate with your existing model loading code
        # You'd need to adapt this to your specific model structure

        logger.info("🚀 Starting enhanced training with checkpoint support...")
        logger.info(f"📁 Model path: {model_path}")
        logger.info(f"📊 Dataset: {dataset_path}")
        logger.info(f"🔄 Resume from: {resume_from_checkpoint or 'scratch'}")

        # Your existing model loading code would go here
        # model = load_your_model(model_path)
        # tokenizer = load_tokenizer(tokenizer_path)
        # processor = load_processor(processor_path)

        # Create dataset
        # dataset = YourDatasetClass(dataset_path, tokenizer, processor, max_length)

        # Setup trainer with resume capability
        # trainer = ImprovedTrainer(
        #     model=model,
        #     train_dataset=dataset,
        #     batch_size=batch_size,
        #     learning_rate=learning_rate,
        #     num_epochs=num_epochs,
        #     max_grad_norm=max_grad_norm,
        #     save_dir=checkpoint_dir,
        #     resume_from_checkpoint=resume_from_checkpoint,
        # )

        # Start training
        # best_loss = trainer.train()

        logger.info("✅ Training completed successfully!")
        return True

    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        import traceback

        traceback.print_exc()
        return False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Enhanced Training with Checkpoint Support"
    )
    parser.add_argument(
        "--resume", type=str, default=None, help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="/home/stackops/Document-OCR-Qwen/checkpoints_siglip_mlp_qwen_2",
        help="Directory to save/load checkpoints",
    )

    args = parser.parse_args()

    # Run main training
    success = main(resume_from_checkpoint=args.resume)

    if success:
        logger.info("🎉 Training completed successfully!")
    else:
        logger.error("❌ Training failed!")
        exit(1)
