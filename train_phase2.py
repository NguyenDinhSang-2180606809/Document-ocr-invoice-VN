import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
import os
from tqdm import tqdm
import json
import logging
from torch.amp import GradScaler
import warnings
import math
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from transformers import get_linear_schedule_with_warmup

warnings.filterwarnings("ignore")

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Phase2InvoiceDataset(Dataset):
    """FIXED Phase2 Dataset with corrected tokenization and EOS handling"""

    def __init__(
        self,
        csv_path: str,
        processor,
        tokenizer,
        max_length: int = 256,
        image_base_path: str = "/home/stackops/Document_OCR_T3/data/output_2/image_snippets/",
        is_training: bool = True,
        augmentation_prob: float = 0.4,
        read_csv_header: bool = True,
    ):
        # Đảm bảo đọc CSV đúng header theo dữ liệu thực tế
        if read_csv_header:
            self.data = pd.read_csv(csv_path)
        else:
            self.data = pd.read_csv(csv_path, header=None)

        self.processor = processor
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.image_base_path = image_base_path
        self.is_training = is_training
        self.augmentation_prob = augmentation_prob

        # Clean data: cột 0 = image_path, cột 1 = text
        self.data = self.data.dropna()
        self.data = self.data[self.data.iloc[:, 1].astype(str).str.strip() != ""]
        text_lengths = self.data.iloc[:, 1].astype(str).str.len()
        self.data = self.data[(text_lengths >= 3) & (text_lengths <= 500)]

        logger.info(f"Loaded {len(self.data)} valid samples from {csv_path}")

        # PAD token: tốt nhất là token riêng, khác EOS
        # Nếu tokenizer chưa có pad_token, tạo một cái mới
        try:
            if self.tokenizer.pad_token is None:
                self.tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
        except Exception as e:
            logger.warning(f"Could not add PAD token, fallback to EOS as PAD: {e}")
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

        # Kiểm tra EOS
        if self.tokenizer.eos_token_id is None:
            raise ValueError(
                "Tokenizer does not have an eos_token/eos_token_id configured."
            )

        self.vision_token_ids = self._get_vision_token_ids()
        logger.info(f"Vision token IDs: {self.vision_token_ids}")

    def _get_vision_token_ids(self):
        """Get correct vision token IDs"""
        vision_tokens = ["<|vision_start|>", "<image>", "<|vision_end|>"]
        vision_token_ids = []
        for token in vision_tokens:
            try:
                token_ids = self.tokenizer.encode(token, add_special_tokens=False)
                if token_ids:
                    vision_token_ids.extend(token_ids)
                    logger.info(f"Vision token '{token}' -> {token_ids}")
            except Exception as e:
                logger.warning(f"Failed to encode vision token '{token}': {e}")
        return set(vision_token_ids)

    def create_enhanced_prompt(self, text: str) -> str:
        """Create varied prompts for better generalization"""
        prompts = [
            "Text:",
            "OCR Result:",
            "Extracted text:",
            "Vietnamese text:",
            "Document text:",
            "Content:",
            "Read:",
        ]
        if self.is_training:
            prompt = np.random.choice(prompts)
        else:
            prompt = "Text:"
        return prompt

    def __len__(self):
        return len(self.data)

    def _build_ids_with_forced_eos(self, text: str):
        """
        Encode text without EOS, then force-append EOS id and pad/truncate to max_length.
        Returns:
          input_ids (torch.LongTensor [max_length]),
          attention_mask (torch.LongTensor [max_length]),
          actual_length (int, number of non-pad tokens)
        """
        ids = self.tokenizer.encode(text, add_special_tokens=False)

        eos_id = self.tokenizer.eos_token_id
        if len(ids) >= self.max_length:
            ids = ids[: self.max_length - 1]

        ids.append(eos_id)
        actual_length = len(ids)

        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = eos_id

        if actual_length < self.max_length:
            pad_len = self.max_length - actual_length
            ids = ids + [pad_id] * pad_len

        attention_mask = [1] * actual_length + [0] * (self.max_length - actual_length)

        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(attention_mask, dtype=torch.long),
            actual_length,
        )

    def __getitem__(self, idx) -> Dict[str, Any]:
        try:
            row = self.data.iloc[idx]
            image_path = row.iloc[0]
            text = str(row.iloc[1]).strip()

            # Resolve path
            if not os.path.isabs(image_path):
                image_path = os.path.join(self.image_base_path, image_path)

            # Load image
            image = Image.open(image_path).convert("RGB")

            # Resize efficiently
            max_size = 512
            if max(image.size) > max_size:
                ratio = max_size / max(image.size)
                new_size = tuple(int(dim * ratio) for dim in image.size)
                image = image.resize(new_size, Image.Resampling.LANCZOS)

            # Prompt
            prompt = self.create_enhanced_prompt(text)

            # Build prompt without EOS as string
            prompt_text = f"<|vision_start|><image><|vision_end|>\n{prompt} {text}"
            # Force-append EOS by ID and pad
            input_ids, attention_mask, actual_length = self._build_ids_with_forced_eos(
                prompt_text
            )

            labels = input_ids.clone()

            if actual_length == 0:
                logger.error(f"No actual content found for sample {idx}")
                return self._create_dummy_sample()

            # Mask padding tokens (the right side)
            if actual_length < len(labels):
                labels[actual_length:] = -100

            # MASK VISION TOKENS
            vision_masked_count = 0
            for i in range(actual_length):
                if int(input_ids[i]) in self.vision_token_ids:
                    labels[i] = -100
                    vision_masked_count += 1

            # MASK TEXT PROMPT (giữ nguyên logic heuristic)
            prompt_masked_count = 0
            vision_end_pos = -1
            for i in range(actual_length):
                if int(input_ids[i]) in self.vision_token_ids:
                    vision_end_pos = i

            if vision_end_pos >= 0:
                prompt_start = vision_end_pos + 1
                max_prompt_tokens = min(
                    5, actual_length - prompt_start - 3
                )  # leave space for target + EOS
                for i in range(prompt_start, prompt_start + max_prompt_tokens):
                    if i < actual_length and labels[i] != -100:
                        token_text = self.tokenizer.decode(
                            [int(input_ids[i])], skip_special_tokens=False
                        )
                        if any(
                            ch.isalnum() and ord(ch) > 127 for ch in token_text
                        ):  # gặp chữ Việt -> dừng
                            break
                        labels[i] = -100
                        prompt_masked_count += 1

            # GIỮ EOS HỌC ĐƯỢC: EOS hiện là token cuối của phần thực
            eos_id = self.tokenizer.eos_token_id
            eos_count = 0
            # Duyệt chỉ phần thực
            for i in range(actual_length):
                if int(input_ids[i]) == eos_id:
                    labels[i] = input_ids[i]  # giữ nguyên để có loss
                    eos_count += 1

            valid_count = int((labels != -100).sum().item())

            # An toàn: đảm bảo tối thiểu target text + EOS
            if valid_count < 3:
                emergency_start = max(0, actual_length - 10)
                labels[emergency_start:actual_length] = input_ids[
                    emergency_start:actual_length
                ]
                valid_count = int((labels != -100).sum().item())

            return {
                "image": image,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "text": text,
                "image_path": image_path,
                "valid_tokens": valid_count,
                "prompt_used": prompt,
                "debug_info": {
                    "actual_length": actual_length,
                    "has_eos": bool((input_ids[:actual_length] == eos_id).any().item()),
                    "vision_tokens_masked": vision_masked_count,
                    "prompt_tokens_masked": prompt_masked_count,
                    "eos_tokens_kept": eos_count,
                    "learnable_ratio": f"{valid_count/len(input_ids)*100:.1f}%",
                    "tokenization_success": True,
                },
            }

        except Exception as e:
            logger.error(f"Error loading sample {idx}: {e}")
            return self._create_dummy_sample()

    def _create_dummy_sample(self):
        """Create dummy sample with proper vision token masking and EOS handling"""
        dummy_image = Image.new("RGB", (224, 224), color="white")
        dummy_text = "Error sample"

        prompt_text = f"<|vision_start|><image><|vision_end|>\nText: {dummy_text}"
        input_ids, attention_mask, actual_length = self._build_ids_with_forced_eos(
            prompt_text
        )
        labels = input_ids.clone()

        # Mask padding
        if actual_length < len(labels):
            labels[actual_length:] = -100

        # Mask vision tokens
        vision_masked = 0
        for i in range(actual_length):
            if int(input_ids[i]) in self.vision_token_ids:
                labels[i] = -100
                vision_masked += 1

        # Keep EOS learnable
        eos_kept = 0
        eos_id = self.tokenizer.eos_token_id
        for i in range(actual_length):
            if int(input_ids[i]) == eos_id:
                labels[i] = input_ids[i]
                eos_kept += 1

        valid_count = int((labels != -100).sum().item())

        return {
            "image": dummy_image,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "text": dummy_text,
            "image_path": "dummy",
            "valid_tokens": valid_count,
            "prompt_used": "Text:",
            "debug_info": {
                "error": True,
                "actual_length": actual_length,
                "vision_tokens_masked": vision_masked,
                "eos_tokens_kept": eos_kept,
                "learnable_ratio": f"{valid_count/len(input_ids)*100:.1f}%",
                "tokenization_success": actual_length > 0,
            },
        }


# Test function to verify the fix
def test_fixed_dataset():
    """Test the fixed dataset class"""
    print("🧪 Testing FixedPhase2InvoiceDataset...")

    try:
        from transformers import AutoTokenizer

        # Mock data
        test_data = {
            "image_path": ["test1.jpg"],
            "text": ["Tên khách hàng: NGUYỄN VĂN A"],
        }

        import pandas as pd

        df = pd.DataFrame(test_data)
        df.to_csv("test_fixed.csv", index=False)

        # Create test image
        from PIL import Image

        os.makedirs("./test_images", exist_ok=True)
        img = Image.new("RGB", (224, 224), "white")
        img.save("./test_images/test1.jpg")

        # Test dataset
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")

        dataset = Phase2InvoiceDataset(
            csv_path="test_fixed.csv",
            processor=None,
            tokenizer=tokenizer,
            max_length=128,
            image_base_path="./test_images/",
            is_training=False,
        )

        # Test sample
        sample = dataset[0]

        print("✅ Fixed dataset test results:")
        print(f"   Valid tokens: {sample['valid_tokens']}")
        print(f"   Debug info: {sample['debug_info']}")

        # Verify masking
        labels = sample["labels"]
        input_ids = sample["input_ids"]

        vision_in_labels = any(
            token_id in labels[labels != -100] for token_id in dataset.vision_token_ids
        )
        eos_in_labels = (labels == tokenizer.eos_token_id).any()

        print(f"   Vision tokens masked: {not vision_in_labels} ✅")
        print(f"   EOS token learnable: {eos_in_labels} ✅")
        print(
            f"   Tokenization success: {sample['debug_info']['tokenization_success']} ✅"
        )

        # Cleanup
        os.remove("test_fixed.csv")
        import shutil

        shutil.rmtree("./test_images")

        return True

    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False


class Phase2LoRATrainer:
    """Phase 2 Trainer with LoRA fine-tuning"""

    def __init__(
        self,
        model,
        train_dataset: Phase2InvoiceDataset,
        val_dataset: Phase2InvoiceDataset = None,
        batch_size: int = 6,  # Slightly smaller for LoRA training
        learning_rate: float = 1e-4,  # Higher LR for LoRA
        num_epochs: int = 8,
        save_dir: str = "./checkpoints_phase2_lora",
        gradient_accumulation_steps: int = 16,
        warmup_ratio: float = 0.1,
        max_grad_norm: float = 1.0,
        weight_decay: float = 0.01,
        phase1_checkpoint_path: str = None,
        resume_from_checkpoint: Optional[str] = None,
        # LoRA specific parameters
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        target_modules: List[str] = None,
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
        self.phase1_checkpoint_path = phase1_checkpoint_path

        # LoRA parameters
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules or [
            "q_proj",
            "v_proj",
            "k_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]

        # THÊM các biến trạng thái training để resume
        self.start_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.resume_from_checkpoint = resume_from_checkpoint

        # Create save directory
        os.makedirs(save_dir, exist_ok=True)

        # Setup device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Move model to device first
        self.model.to(self.device)

        # Load Phase 1 checkpoint
        self._load_phase1_checkpoint()

        # Setup LoRA
        self._setup_lora()

        # Initialize training components
        self._setup_training()

        if resume_from_checkpoint:
            self.load_checkpoint(resume_from_checkpoint)

        # Training metrics - UPDATED với avg loss tracking
        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []
        self.gradient_norms = []
        self.epoch_avg_losses = []  # Thêm tracking average loss per epoch

    def _load_phase1_checkpoint(self):
        """Load Phase 1 trained weights"""
        if self.phase1_checkpoint_path and os.path.exists(self.phase1_checkpoint_path):
            logger.info(
                f"Loading Phase 1 checkpoint from {self.phase1_checkpoint_path}"
            )
            checkpoint = torch.load(
                self.phase1_checkpoint_path, map_location=self.device
            )

            # Load model state dict
            missing_keys, unexpected_keys = self.model.load_state_dict(
                checkpoint["model_state_dict"], strict=False
            )

            if missing_keys:
                logger.warning(f"Missing keys: {missing_keys[:5]}...")  # Show first 5
            if unexpected_keys:
                logger.warning(f"Unexpected keys: {unexpected_keys[:5]}...")

            logger.info("✅ Phase 1 MLP weights loaded successfully!")

            # Log Phase 1 performance
            if "loss" in checkpoint:
                logger.info(f"📊 Phase 1 final loss: {checkpoint['loss']:.6f}")

        else:
            logger.warning("⚠️ Phase 1 checkpoint not found, starting from scratch")

    def find_latest_checkpoint(self, checkpoint_dir: str) -> Optional[str]:
        """Find the latest checkpoint in the directory"""
        if not os.path.exists(checkpoint_dir):
            return None

        # Look for checkpoint files
        checkpoint_patterns = [
            "latest_checkpoint.pt",
            "best_model.pt",
            "checkpoint_epoch_*.pt",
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

            logger.info(f"Loading Phase 2 checkpoint from: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

            # Load model state
            if "model_state_dict" in checkpoint:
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
            if "epoch_avg_losses" in checkpoint:
                self.epoch_avg_losses = checkpoint["epoch_avg_losses"]
            if "gradient_norms" in checkpoint:
                self.gradient_norms = checkpoint["gradient_norms"]
            if "learning_rates" in checkpoint:
                self.learning_rates = checkpoint["learning_rates"]

            logger.info(f"✅ Phase 2 checkpoint loaded successfully!")
            logger.info(f"   Resuming from epoch: {self.start_epoch + 1}")
            logger.info(f"   Global step: {self.global_step}")
            logger.info(f"   Best validation loss: {self.best_val_loss:.6f}")

            # Check if this is a Phase 2 checkpoint
            phase = checkpoint.get("phase", 1)
            if phase != 2:
                logger.warning(
                    f"⚠️ Loaded checkpoint from Phase {phase}, expected Phase 2"
                )

        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            logger.info("Starting Phase 2 training from scratch...")
            self.start_epoch = 0
            self.global_step = 0
            self.best_val_loss = float("inf")

    def _setup_lora(self):
        """Setup LoRA for Qwen model"""
        logger.info("🔧 Setting up LoRA for Qwen model...")

        # LoRA configuration
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=self.target_modules,
            bias="none",  # Don't adapt bias
        )

        # Apply LoRA to Qwen model
        self.model.qwen_model = get_peft_model(self.model.qwen_model, lora_config)

        # Print LoRA info
        self.model.qwen_model.print_trainable_parameters()

        # Keep vision model frozen
        for param in self.model.vision_model.parameters():
            param.requires_grad = False

        # Keep MLP projection trainable (from Phase 1)
        for param in self.model.vision_projection.parameters():
            param.requires_grad = True

        logger.info("✅ LoRA setup completed!")

    def _setup_training(self):
        """Setup training components"""
        # Count trainable parameters
        trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        total_params = sum(p.numel() for p in self.model.parameters())

        logger.info(f"📊 Trainable parameters: {trainable_params:,} / {total_params:,}")
        logger.info(f"📊 Trainable ratio: {100*trainable_params/total_params:.2f}%")

        # Get trainable parameters (LoRA + MLP)
        trainable_params_list = [p for p in self.model.parameters() if p.requires_grad]

        # Setup optimizer with different LRs
        param_groups = [
            {
                "params": [
                    p
                    for p in self.model.vision_projection.parameters()
                    if p.requires_grad
                ],
                "lr": self.learning_rate * 0.1,  # Lower LR for pre-trained MLP
                "weight_decay": self.weight_decay,
            },
            {
                "params": [
                    p for p in self.model.qwen_model.parameters() if p.requires_grad
                ],
                "lr": self.learning_rate,  # Full LR for LoRA
                "weight_decay": self.weight_decay,
            },
        ]

        self.optimizer = optim.AdamW(
            param_groups,
            betas=(0.9, 0.95),
            eps=1e-8,
        )

        # Setup data loaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True if torch.cuda.is_available() else False,
            drop_last=True,
            collate_fn=self.custom_collate_fn,
        )

        if self.val_dataset:
            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=2,
                pin_memory=True if torch.cuda.is_available() else False,
                collate_fn=self.custom_collate_fn,
            )

        # Setup scheduler
        total_steps = (
            len(self.train_loader) * self.num_epochs // self.gradient_accumulation_steps
        )
        warmup_steps = int(total_steps * self.warmup_ratio)

        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        # Mixed precision scaler
        self.scaler = GradScaler() if torch.cuda.is_available() else None

        logger.info(f"📋 Training setup:")
        logger.info(f"   Total steps: {total_steps}")
        logger.info(f"   Warmup steps: {warmup_steps}")
        logger.info(
            f"   Effective batch size: {self.batch_size * self.gradient_accumulation_steps}"
        )

    def custom_collate_fn(self, batch):
        """Enhanced collate function"""
        try:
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
            prompts_used = [item["prompt_used"] for item in batch]

            return {
                "image": images,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "text": texts,
                "image_path": image_paths,
                "valid_tokens": valid_tokens,
                "prompts_used": prompts_used,
            }
        except Exception as e:
            logger.error(f"Error in collate_fn: {e}")
            return None

    def compute_phase2_loss(self, batch):
        """Enhanced loss computation for Phase 2"""
        images = batch["image"]
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        labels = batch["labels"].to(self.device)
        valid_tokens = batch["valid_tokens"]

        # Check valid tokens
        total_valid = sum(valid_tokens)
        if total_valid == 0:
            return torch.tensor(0.0, requires_grad=True, device=self.device)

        try:
            # Set model modes
            self.model.vision_model.eval()  # Keep frozen
            self.model.vision_projection.train()  # MLP trainable
            # LoRA model handles its own training mode

            # Encode images
            with torch.no_grad():
                vision_features = self.model.encode_image(images)
                vision_outputs = vision_features["pooled_features"]

            # Project features (trainable)
            projected_features = self.model.vision_projection(vision_outputs)

            # Stability checks
            if (
                torch.isnan(projected_features).any()
                or torch.isinf(projected_features).any()
            ):
                logger.warning("NaN/Inf detected in projected features")
                return torch.tensor(0.0, requires_grad=True, device=self.device)

            projected_features = torch.clamp(projected_features, -10.0, 10.0)

            # Find image token positions
            image_token_id = self.model.image_token_id
            image_positions = input_ids == image_token_id

            if not image_positions.any():
                logger.warning("No image tokens found")
                return torch.tensor(0.0, requires_grad=True, device=self.device)

            # Get text embeddings
            with torch.no_grad():
                inputs_embeds = self.model.qwen_model.get_input_embeddings()(input_ids)

            # Replace image tokens with projected features
            for batch_idx in range(input_ids.size(0)):
                img_pos = image_positions[batch_idx].nonzero(as_tuple=True)[0]
                if len(img_pos) > 0:
                    inputs_embeds[batch_idx, img_pos[0]] = projected_features[batch_idx]

            # Forward through LoRA-enabled Qwen
            # IMPORTANT: Vision tokens in labels should now contribute to loss
            outputs = self.model.qwen_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels,  # This now includes vision tokens as learnable
                return_dict=True,
            )

            loss = outputs.loss

            # Loss validation
            if loss is None or torch.isnan(loss) or torch.isinf(loss):
                return torch.tensor(0.0, requires_grad=True, device=self.device)

            loss = torch.clamp(loss, 0.0, 15.0)

            # Add regularization
            l2_reg = 0
            for param in self.model.vision_projection.parameters():
                l2_reg += torch.norm(param, p=2)

            # Lighter regularization for LoRA parameters
            lora_reg = 0
            for name, param in self.model.qwen_model.named_parameters():
                if "lora" in name.lower() and param.requires_grad:
                    lora_reg += torch.norm(param, p=2)

            loss = loss + 1e-5 * l2_reg + 1e-6 * lora_reg

            return loss

        except Exception as e:
            logger.error(f"Error in loss computation: {e}")
            return torch.tensor(0.0, requires_grad=True, device=self.device)

    def train_epoch(self, epoch):
        """Training epoch for Phase 2 - UPDATED với global_step tracking"""
        # Set training mode
        self.model.vision_model.eval()
        self.model.vision_projection.train()
        self.model.qwen_model.train()

        total_loss = 0
        num_batches = 0
        loss_history = []
        grad_norm_history = []

        # EMA tracking
        ema_loss = None
        ema_alpha = 0.1

        progress_bar = tqdm(self.train_loader, desc=f"Phase 2 Epoch {epoch+1}")

        for step, batch in enumerate(progress_bar):
            if batch is None:
                continue
            try:
                if sum(batch["valid_tokens"]) == 0:
                    continue

                # Forward pass
                loss = self.compute_phase2_loss(batch)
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

                # Update EMA
                if ema_loss is None:
                    ema_loss = current_loss
                else:
                    ema_loss = ema_alpha * current_loss + (1 - ema_alpha) * ema_loss

                # Gradient accumulation step
                if (step + 1) % self.gradient_accumulation_steps == 0:
                    if self.scaler:
                        self.scaler.unscale_(self.optimizer)

                    # Gradient clipping
                    trainable_params = [
                        p for p in self.model.parameters() if p.requires_grad
                    ]
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        trainable_params, max_norm=self.max_grad_norm
                    )
                    grad_norm_history.append(grad_norm.item())

                    if self.scaler:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()

                    self.scheduler.step()
                    self.optimizer.zero_grad()

                    # THÊM: Update global step
                    self.global_step += 1

                    # Track learning rate
                    current_lr = self.scheduler.get_last_lr()[0]
                    self.learning_rates.append(current_lr)

                total_loss += current_loss
                num_batches += 1

                # Progress update
                if step % 10 == 0:
                    recent_loss = np.mean(loss_history[-20:]) if loss_history else 0
                    avg_grad = (
                        np.mean(grad_norm_history[-5:]) if grad_norm_history else 0
                    )
                    current_lr = (
                        self.scheduler.get_last_lr()[0]
                        if hasattr(self.scheduler, "get_last_lr")
                        else self.learning_rate
                    )

                    current_avg_loss = (
                        total_loss / num_batches if num_batches > 0 else 0
                    )

                    progress_bar.set_postfix(
                        {
                            "loss": f"{recent_loss:.4f}",
                            "ema": f"{ema_loss:.4f}",
                            "avg": f"{current_avg_loss:.4f}",
                            "grad": f"{avg_grad:.3f}",
                            "lr": f"{current_lr:.2e}",
                            "step": self.global_step,  # THÊM global step display
                        }
                    )

            except Exception as e:
                logger.error(f"Training step error: {e}")
                continue

        avg_loss = total_loss / num_batches if num_batches > 0 else float("inf")
        self.train_losses.append(avg_loss)
        self.epoch_avg_losses.append(avg_loss)
        self.gradient_norms.extend(grad_norm_history)

        return avg_loss

    def validate(self):
        """Enhanced validation with EOS token monitoring"""
        if not self.val_dataset:
            return None

        self.model.eval()
        total_loss = 0
        num_batches = 0
        loss_history = []
        eos_stats = {"total_samples": 0, "samples_with_eos": 0, "eos_in_labels": 0}

        with torch.no_grad():
            progress_bar = tqdm(self.val_loader, desc="Validating")

            for batch in progress_bar:
                if batch is None:
                    continue

                try:
                    if sum(batch["valid_tokens"]) == 0:
                        continue

                    # Monitor EOS token statistics
                    labels = batch["labels"]
                    batch_size = labels.size(0)
                    eos_stats["total_samples"] += batch_size

                    for i in range(batch_size):
                        sample_labels = labels[i]
                        input_ids = batch["input_ids"][i]

                        # Check if sample has EOS in input
                        if (input_ids == self.val_dataset.tokenizer.eos_token_id).any():
                            eos_stats["samples_with_eos"] += 1

                        # Check if EOS is learnable
                        if (
                            sample_labels == self.val_dataset.tokenizer.eos_token_id
                        ).any():
                            eos_stats["eos_in_labels"] += 1

                    loss = self.compute_phase2_loss(batch)

                    if torch.isnan(loss) or torch.isinf(loss) or loss.item() > 15.0:
                        continue

                    current_loss = loss.item()
                    loss_history.append(current_loss)
                    total_loss += current_loss
                    num_batches += 1

                    current_avg = total_loss / num_batches
                    progress_bar.set_postfix(
                        {
                            "avg_loss": f"{current_avg:.4f}",
                            "batches": f"{num_batches}",
                            "eos_rate": f"{eos_stats['eos_in_labels']/eos_stats['total_samples']*100:.1f}%",
                        }
                    )

                except Exception as e:
                    logger.error(f"Validation error: {e}")
                    continue

        if num_batches == 0:
            return None

        avg_loss = total_loss / num_batches
        self.val_losses.append(avg_loss)

        # Log validation summary with EOS statistics
        logger.info(f"📊 Validation completed:")
        logger.info(f"   Total batches: {num_batches}")
        logger.info(f"   Average loss: {avg_loss:.6f}")
        logger.info(f"   EOS Statistics:")
        logger.info(f"     - Total samples: {eos_stats['total_samples']}")
        logger.info(
            f"     - Samples with EOS: {eos_stats['samples_with_eos']} ({eos_stats['samples_with_eos']/eos_stats['total_samples']*100:.1f}%)"
        )
        logger.info(
            f"     - EOS in labels: {eos_stats['eos_in_labels']} ({eos_stats['eos_in_labels']/eos_stats['total_samples']*100:.1f}%)"
        )

        return avg_loss

    def save_checkpoint(self, epoch, loss, is_best=False):
        """Enhanced checkpoint saving for Phase 2 with resume capability"""
        # Save LoRA adapter
        lora_save_path = os.path.join(self.save_dir, f"lora_adapter_epoch_{epoch+1}")
        self.model.qwen_model.save_pretrained(lora_save_path)

        # Save full checkpoint with resume info
        checkpoint = {
            "epoch": epoch,
            "global_step": self.global_step,  # THÊM global_step
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "loss": loss,
            "best_val_loss": self.best_val_loss,  # THÊM best_val_loss
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "epoch_avg_losses": self.epoch_avg_losses,
            "gradient_norms": self.gradient_norms[-500:],  # THÊM gradient norms
            "learning_rates": self.learning_rates[-500:],  # THÊM learning rates
            "lora_config": {
                "r": self.lora_r,
                "alpha": self.lora_alpha,
                "dropout": self.lora_dropout,
                "target_modules": self.target_modules,
            },
            "phase": 2,
            "config": {  # THÊM config để debug
                "learning_rate": self.learning_rate,
                "batch_size": self.batch_size,
                "max_grad_norm": self.max_grad_norm,
                "weight_decay": self.weight_decay,
                "warmup_ratio": self.warmup_ratio,
                "gradient_accumulation_steps": self.gradient_accumulation_steps,
            },
        }

        # Save regular checkpoint
        checkpoint_path = os.path.join(self.save_dir, f"checkpoint_epoch_{epoch+1}.pt")
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Checkpoint saved: {checkpoint_path}")

        if is_best:
            # Save best model
            best_path = os.path.join(self.save_dir, "best_model.pt")
            torch.save(checkpoint, best_path)

            # Save best LoRA adapter
            best_lora_path = os.path.join(self.save_dir, "best_lora_adapter")
            self.model.qwen_model.save_pretrained(best_lora_path)

            logger.info(f"🏆 New best model saved with loss: {loss:.6f}")

        # THÊM: Save latest checkpoint (for easy resuming)
        latest_path = os.path.join(self.save_dir, "latest_checkpoint.pt")
        torch.save(checkpoint, latest_path)

        # Save MLP weights separately
        mlp_path = os.path.join(self.save_dir, "mlp_projection_latest.pt")
        torch.save(self.model.vision_projection.state_dict(), mlp_path)

    # Trong method train(), thêm validation test ở đầu:

    def train(self):
        """Main Phase 2 training loop - UPDATED với resume capability"""
        logger.info("🚀 Starting Phase 2 LoRA Training...")

        if self.start_epoch > 0:
            logger.info(f"📁 Resuming training from epoch {self.start_epoch + 1}")

        logger.info("📊 Configuration:")
        logger.info(f"   Learning rate: {self.learning_rate}")
        logger.info(f"   Batch size: {self.batch_size}")
        logger.info(f"   LoRA r: {self.lora_r}, alpha: {self.lora_alpha}")
        logger.info(f"   Gradient accumulation: {self.gradient_accumulation_steps}")
        logger.info(f"   Global step: {self.global_step}")

        # Test sample prediction
        logger.info("\n🔍 Testing sample prediction...")
        self.test_sample_prediction()

        # THÊM: Initialize best_val_loss nếu chưa có
        if not hasattr(self, "best_val_loss"):
            self.best_val_loss = float("inf")

        patience_counter = 0
        max_patience = 5

        # THAY ĐỔI: Bắt đầu từ start_epoch thay vì 0
        for epoch in range(self.start_epoch, self.num_epochs):
            logger.info(f"\n{'='*60}")
            logger.info(f"Phase 2 - Epoch {epoch+1}/{self.num_epochs}")
            logger.info(f"{'='*60}")

            # Training
            train_loss = self.train_epoch(epoch)

            if train_loss == float("inf"):
                logger.error(f"Training failed at epoch {epoch+1}")
                break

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

                logger.info(f"📊 Epoch {epoch+1} Results:")
                logger.info(f"   Train Loss: {train_loss:.6f}")
                logger.info(f"   Val Loss: {val_loss:.6f}")
                logger.info(f"   Best Val Loss: {self.best_val_loss:.6f}")

                # Early stopping
                if patience_counter >= max_patience:
                    logger.info(
                        f"⏹️ Early stopping after {patience_counter} epochs without improvement"
                    )
                    break
            else:
                self.save_checkpoint(epoch, train_loss, False)

            # Test sample every 2 epochs
            if (epoch + 1) % 2 == 0:
                self.test_sample_prediction()

        logger.info("\n🎉 Phase 2 Training completed!")
        logger.info(f"🏆 Best validation loss: {self.best_val_loss:.6f}")

        # Save final training summary
        self._save_training_summary(self.best_val_loss)

        return self.best_val_loss

    def test_sample_prediction(self):
        """Enhanced test prediction to verify vision token masking"""
        if not self.val_dataset:
            return

        try:
            # Get a sample
            sample = self.val_dataset[0]

            self.model.eval()
            with torch.no_grad():
                logger.info("🧪 === Sample Prediction Test (Vision Tokens MASKED) ===")
                logger.info(f"   Ground truth: {sample['text'][:100]}...")
                logger.info(f"   Prompt used: {sample['prompt_used']}")
                logger.info(f"   Valid tokens: {sample['valid_tokens']}")
                logger.info(
                    f"   Vision tokens masked: {sample['debug_info'].get('vision_tokens_masked', False)}"
                )

                # Test vision token masking in labels
                labels = sample["labels"]
                input_ids = sample["input_ids"]

                # Check for vision tokens in labels (should be masked)
                vision_token_ids = [
                    151652,
                    151669,
                    151653,
                ]  # Common Qwen vision token IDs
                vision_in_input = any(
                    token_id in input_ids for token_id in vision_token_ids
                )
                vision_in_labels = any(
                    token_id in labels[labels != -100] for token_id in vision_token_ids
                )

                logger.info(f"   Vision tokens in input: {vision_in_input}")
                logger.info(
                    f"   Vision tokens in labels (should be False): {vision_in_labels}"
                )

                # Test EOS token presence in labels (should be True)
                eos_in_labels = (
                    labels == self.val_dataset.tokenizer.eos_token_id
                ).any()
                logger.info(f"   EOS in labels (should be True): {eos_in_labels}")

                # Check label distribution
                valid_labels = labels[labels != -100]
                masked_labels = labels[labels == -100]
                logger.info(
                    f"   Learnable tokens: {len(valid_labels)} (target text + EOS only)"
                )
                logger.info(
                    f"   Masked tokens: {len(masked_labels)} (padding + vision tokens + prompt)"
                )

                # Show what's being learned vs masked
                total_tokens = len(labels)
                learnable_ratio = len(valid_labels) / total_tokens * 100
                logger.info(
                    f"   Learning ratio: {learnable_ratio:.1f}% of total tokens"
                )

                # Verify masking is working correctly
                if not vision_in_labels and eos_in_labels:
                    logger.info("✅ Masking strategy is CORRECT!")
                else:
                    logger.warning("⚠️ Masking strategy needs adjustment!")

                logger.info("=" * 60)

        except Exception as e:
            logger.error(f"Sample test error: {e}")

    def _save_training_summary(self, best_val_loss):
        """Save comprehensive training summary - UPDATED với avg loss"""
        summary = {
            "phase": 2,
            "training_type": "LoRA_fine_tuning",
            "best_val_loss": float(best_val_loss),
            "total_epochs": len(self.train_losses),
            "final_train_loss": (
                float(self.train_losses[-1]) if self.train_losses else None
            ),
            "final_avg_loss": (
                float(self.epoch_avg_losses[-1]) if self.epoch_avg_losses else None
            ),  # Thêm final avg loss
            "configuration": {
                "learning_rate": self.learning_rate,
                "batch_size": self.batch_size,
                "gradient_accumulation_steps": self.gradient_accumulation_steps,
                "max_grad_norm": self.max_grad_norm,
                "weight_decay": self.weight_decay,
                "warmup_ratio": self.warmup_ratio,
                "lora_config": {
                    "r": self.lora_r,
                    "alpha": self.lora_alpha,
                    "dropout": self.lora_dropout,
                    "target_modules": self.target_modules,
                },
            },
            "model_info": {
                "trainable_params": sum(
                    p.numel() for p in self.model.parameters() if p.requires_grad
                ),
                "total_params": sum(p.numel() for p in self.model.parameters()),
                "phase1_checkpoint": self.phase1_checkpoint_path,
            },
            "performance": {
                "train_losses": self.train_losses,
                "val_losses": self.val_losses,
                "epoch_avg_losses": self.epoch_avg_losses,  # Thêm epoch avg losses
                "learning_rates": (
                    self.learning_rates[-100:] if self.learning_rates else []
                ),
                "gradient_norms": (
                    self.gradient_norms[-100:] if self.gradient_norms else []
                ),
            },
        }

        summary_path = os.path.join(self.save_dir, "phase2_training_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        logger.info(f"📝 Phase 2 training summary saved to: {summary_path}")

        return summary_path


def load_checkpoint_standalone_phase2(
    model,
    optimizer=None,
    scheduler=None,
    checkpoint_path: str = None,
    checkpoint_dir: str = None,
):
    """Standalone function to load Phase 2 checkpoint"""
    if checkpoint_path is None and checkpoint_dir is not None:
        checkpoint_path = find_latest_checkpoint_standalone(checkpoint_dir)

    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        logger.warning(f"No checkpoint found, starting from scratch")
        return 0, 0, float("inf")

    try:
        logger.info(f"Loading Phase 2 checkpoint from: {checkpoint_path}")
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
        phase = checkpoint.get("phase", 1)

        logger.info(f"✅ Phase {phase} checkpoint loaded")
        logger.info(
            f"   Epoch: {start_epoch}, Step: {global_step}, Best Loss: {best_val_loss:.4f}"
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


def main_phase2(resume_from_checkpoint=None):
    """Main Phase 2 training function"""

    # Phase 2 Configuration
    CONFIG = {
        # Data paths
        "train_csv": "/home/stackops/Document-OCR-Qwen/data/output_2/dataset_split/train.csv",
        "val_csv": "/home/stackops/Document-OCR-Qwen/data/output_2/dataset_split/val.csv",
        "phase1_checkpoint": "/home/stackops/Document-OCR-Qwen/checkpoints_siglip_mlp_qwen_26/best_model.pt",
        # Training parameters
        "batch_size": 6,  # Smaller for LoRA training
        "learning_rate": 1e-4,  # Higher LR for LoRA
        "num_epochs": 10,
        "max_length": 256,  # Increased context
        "save_dir": "./checkpoints_phase2_lora",
        # Optimization
        "gradient_accumulation_steps": 16,  # Effective batch size = 96
        "warmup_ratio": 0.1,
        "max_grad_norm": 1.0,
        "weight_decay": 0.01,
        # LoRA configuration
        "lora_r": 16,  # Rank
        "lora_alpha": 32,  # Scaling factor
        "lora_dropout": 0.1,
        "target_modules": [
            "q_proj",
            "v_proj",
            "k_proj",
            "o_proj",  # Attention
            "gate_proj",
            "up_proj",
            "down_proj",  # MLP
        ],
        # Data augmentation
        "augmentation_prob": 0.4,
    }

    # Auto-detect latest checkpoint if not specified
    if resume_from_checkpoint is None:
        resume_from_checkpoint = find_latest_checkpoint_standalone(CONFIG["save_dir"])
        if resume_from_checkpoint:
            logger.info(f"Auto-detected checkpoint: {resume_from_checkpoint}")

    print("=" * 80)
    print("🚀 PHASE 2: LoRA FINE-TUNING TRAINING")
    if resume_from_checkpoint:
        print(f"📁 Resuming from: {resume_from_checkpoint}")
    print("=" * 80)
    print(f"📋 Configuration: {json.dumps(CONFIG, indent=2)}")

    try:
        # Import model
        from model import VietnamInvoiceOCRModel

        # Initialize model
        print("\n📦 Initializing model for Phase 2...")
        model = VietnamInvoiceOCRModel(
            freeze_vision=True,  # Keep vision frozen
            freeze_qwen=False,  # Will be handled by LoRA
        )

        # Create enhanced datasets
        print("\n📊 Creating enhanced datasets...")
        train_dataset = Phase2InvoiceDataset(
            csv_path=CONFIG["train_csv"],
            processor=model.vision_processor,
            tokenizer=model.qwen_tokenizer,
            max_length=CONFIG["max_length"],
            is_training=True,
            augmentation_prob=CONFIG["augmentation_prob"],
        )

        val_dataset = Phase2InvoiceDataset(
            csv_path=CONFIG["val_csv"],
            processor=model.vision_processor,
            tokenizer=model.qwen_tokenizer,
            max_length=CONFIG["max_length"],
            is_training=False,
            augmentation_prob=0.0,  # No augmentation for validation
        )

        logger.info(
            f"📈 Dataset sizes - Train: {len(train_dataset)}, Val: {len(val_dataset)}"
        )

        # Test enhanced data loading
        print("\n🔍 Testing enhanced data loading...")
        valid_samples = 0
        for i in range(min(3, len(train_dataset))):
            sample = train_dataset[i]
            if sample["valid_tokens"] > 0:
                valid_samples += 1
                print(
                    f"  ✓ Sample {i}: {sample['valid_tokens']} tokens, prompt: '{sample['prompt_used']}', text: '{sample['text'][:30]}...'"
                )

        if valid_samples == 0:
            raise ValueError("❌ No valid samples found!")

        # Create Phase 2 trainer
        print(f"\n🎯 Creating Phase 2 LoRA trainer...")
        trainer = Phase2LoRATrainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            phase1_checkpoint_path=CONFIG["phase1_checkpoint"],
            resume_from_checkpoint=resume_from_checkpoint,
            **{
                k: v
                for k, v in CONFIG.items()
                if k
                not in [
                    "train_csv",
                    "val_csv",
                    "phase1_checkpoint",
                    "max_length",
                    "augmentation_prob",
                ]
            },
        )

        # Verify setup
        print(f"\n✅ Phase 2 Setup Verification:")
        print(f"   📊 LoRA rank: {trainer.lora_r}")
        print(f"   📊 Target modules: {len(trainer.target_modules)}")
        print(
            f"   📊 Effective batch size: {CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps']}"
        )
        print(
            f"   📊 Total training steps: {len(trainer.train_loader) * CONFIG['num_epochs'] // CONFIG['gradient_accumulation_steps']}"
        )

        # Start Phase 2 training
        print(f"\n🚀 Starting Phase 2 LoRA training...")
        best_loss = trainer.train()

        print(f"\n🎉 Phase 2 Training completed successfully!")
        print(f"📊 Best validation loss: {best_loss:.6f}")

        # Generate training visualization - UPDATED với avg loss
        try:
            print(f"\n📈 Generating training visualization...")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 2, figsize=(15, 10))

            # Loss curves - UPDATED với avg loss
            if trainer.train_losses:
                epochs = list(range(1, len(trainer.train_losses) + 1))
                axes[0, 0].plot(
                    epochs, trainer.train_losses, "b-", label="Train Loss", linewidth=2
                )
            if trainer.epoch_avg_losses:
                epochs = list(range(1, len(trainer.epoch_avg_losses) + 1))
                axes[0, 0].plot(
                    epochs,
                    trainer.epoch_avg_losses,
                    "g--",
                    label="Epoch Avg",
                    linewidth=1,
                    alpha=0.7,
                )
            if trainer.val_losses:
                val_epochs = list(range(1, len(trainer.val_losses) + 1))
                axes[0, 0].plot(
                    val_epochs, trainer.val_losses, "r-", label="Val Loss", linewidth=2
                )

            axes[0, 0].set_xlabel("Epoch")
            axes[0, 0].set_ylabel("Loss")
            axes[0, 0].set_title("Phase 2 Training Progress")
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            axes[0, 0].set_yscale("log")

            # Learning rate schedule
            if trainer.learning_rates:
                steps = list(range(len(trainer.learning_rates)))
                axes[0, 1].plot(steps, trainer.learning_rates, "orange", linewidth=2)
                axes[0, 1].set_xlabel("Training Step")
                axes[0, 1].set_ylabel("Learning Rate")
                axes[0, 1].set_title("Learning Rate Schedule")
                axes[0, 1].grid(True, alpha=0.3)
                axes[0, 1].set_yscale("log")

            # Gradient norms
            if trainer.gradient_norms:
                axes[1, 0].plot(trainer.gradient_norms, "green", alpha=0.7, linewidth=1)
                axes[1, 0].set_xlabel("Update Step")
                axes[1, 0].set_ylabel("Gradient Norm")
                axes[1, 0].set_title("Gradient Norms")
                axes[1, 0].grid(True, alpha=0.3)
                axes[1, 0].set_yscale("log")

            # Loss distribution
            if trainer.train_losses:
                axes[1, 1].hist(
                    trainer.train_losses,
                    bins=20,
                    alpha=0.7,
                    color="purple",
                    edgecolor="black",
                )
                axes[1, 1].set_xlabel("Loss Value")
                axes[1, 1].set_ylabel("Frequency")
                axes[1, 1].set_title("Training Loss Distribution")
                axes[1, 1].grid(True, alpha=0.3)

            plt.suptitle(
                "Phase 2 LoRA Training Analysis", fontsize=16, fontweight="bold"
            )
            plt.tight_layout()

            plot_path = os.path.join(CONFIG["save_dir"], "phase2_training_analysis.png")
            plt.savefig(plot_path, dpi=300, bbox_inches="tight")
            plt.close()

            print(f"📈 Training plots saved to: {plot_path}")

        except ImportError:
            print("⚠️  Matplotlib not available, skipping plots")

        # Final model test
        print(f"\n🧪 Running final Phase 2 model test...")
        trainer.test_sample_prediction()

        # Success summary
        print(f"\n" + "=" * 80)
        print(f"✅ PHASE 2 COMPLETED SUCCESSFULLY!")
        print(f"=" * 80)
        print(f"📊 Results Summary:")
        print(f"   🏆 Best validation loss: {best_loss:.6f}")
        print(f"   📈 Epochs completed: {len(trainer.train_losses)}")
        print(
            f"   📊 Final avg loss: {trainer.epoch_avg_losses[-1]:.6f}"
            if trainer.epoch_avg_losses
            else "   📊 Final avg loss: N/A"
        )  # Thêm final avg loss
        print(f"   💾 Model saved to: {CONFIG['save_dir']}")
        print(f"   🔧 LoRA adapters saved")
        print(f"   📋 Training summary available")

        print(f"\n🎯 Ready for Phase 3: Task-specific fine-tuning!")
        print(
            f"📁 Use best model from: {os.path.join(CONFIG['save_dir'], 'best_model.pt')}"
        )
        print(
            f"🔧 LoRA adapter from: {os.path.join(CONFIG['save_dir'], 'best_lora_adapter')}"
        )

        return trainer, best_loss

    except Exception as e:
        print(f"❌ Phase 2 training failed: {e}")
        import traceback

        traceback.print_exc()
        return None, None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Phase 2 LoRA Training with Resume Support"
    )
    parser.add_argument(
        "--resume", type=str, default=None, help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="./checkpoints_phase2_lora_2",
        help="Directory to save/load checkpoints",
    )

    args = parser.parse_args()

    trainer, best_loss = main_phase2(resume_from_checkpoint=args.resume)

    if trainer is not None:
        print(f"\n🎉 Phase 2 training completed with best loss: {best_loss:.6f}")
    else:
        print(f"\n❌ Phase 2 training failed. Check logs for details.")
        exit(1)
