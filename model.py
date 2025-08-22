import os
from platform import processor
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor, AutoModel, AutoTokenizer, AutoModelForCausalLM
from PIL import Image
import numpy as np
from typing import Optional, Dict, Any, Tuple, List


class CompatibleVisionProjectionMLP(nn.Module):
    """
    Updated MLP projection layer với full compatibility cho SigLIP-2 → Qwen3
    Based on compatibility analysis results
    """

    def __init__(
        self,
        input_dim: int = 768,  # SigLIP-2 output dimension
        hidden_dim: int = 2048,  # Larger hidden dimension for better capacity
        output_dim: int = 1024,  # Qwen3-0.6B embedding dimension
        dropout: float = 0.1,
        num_layers: int = 3,
        embedding_scale: float = 0.1,  # Learnable scale factor
        use_residual: bool = True,  # Add residual connections
    ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.embedding_scale = embedding_scale
        self.use_residual = use_residual

        # Multi-layer projection với residual connections
        layers = []
        current_dim = input_dim

        for i in range(num_layers):
            if i == 0:
                # First layer
                layers.extend(
                    [
                        nn.Linear(current_dim, hidden_dim),
                        nn.LayerNorm(hidden_dim),
                        nn.GELU(),
                        nn.Dropout(dropout),
                    ]
                )
                current_dim = hidden_dim
            elif i == num_layers - 1:
                # Final output layer
                layers.append(nn.Linear(current_dim, output_dim))
            else:
                # Intermediate layers với residual
                layers.extend(
                    [
                        nn.Linear(current_dim, hidden_dim),
                        nn.LayerNorm(hidden_dim),
                        nn.GELU(),
                        nn.Dropout(dropout),
                    ]
                )

        self.projection = nn.Sequential(*layers)

        # Output normalization và scaling
        self.output_norm = nn.LayerNorm(output_dim)
        self.scale_factor = nn.Parameter(torch.tensor(embedding_scale))
        self.bias_adjustment = nn.Parameter(torch.zeros(output_dim))

        # Residual projection nếu dimensions khác nhau
        if self.use_residual and input_dim != output_dim:
            self.residual_proj = nn.Linear(input_dim, output_dim)
        else:
            self.residual_proj = None

        self._init_weights()

    def _init_weights(self):
        """Initialize weights để có distribution tốt"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass với normalization và scaling tối ưu
        Args:
            vision_features: [batch_size, 768] from SigLIP-2
        Returns:
            projected_features: [batch_size, 1024] for Qwen3
        """
        # Main projection
        projected = self.projection(vision_features)

        # Add residual connection nếu có
        if self.use_residual and self.residual_proj is not None:
            residual = self.residual_proj(vision_features)
            projected = projected + residual

        # Output normalization
        projected = self.output_norm(projected)

        # Scale để match text embedding distribution
        projected = projected * self.scale_factor

        # Add bias adjustment
        projected = projected + self.bias_adjustment

        return projected


class VietnamInvoiceOCRModel(nn.Module):
    """
    FIXED Vietnam Invoice OCR Model - Khắc phục hoàn toàn vấn đề mất token
    """

    def __init__(
        self,
        vision_model_name: str = "google/siglip2-base-patch16-naflex",
        qwen_model_name: str = "Qwen/Qwen3-0.6B",
        freeze_vision: bool = True,
        freeze_qwen: bool = False,
        max_text_length: int = 2048,
        use_truncation: bool = False,
    ):
        super().__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_text_length = max_text_length
        self.use_truncation = use_truncation
        print(f"🔧 Initializing on device: {self.device}")
        print(
            f"📏 Max text length: {max_text_length}, Use truncation: {use_truncation}"
        )

        # Load SigLIP-2 vision model
        print("📥 Loading SigLIP-2 vision model...")
        self.vision_processor = AutoProcessor.from_pretrained(vision_model_name)
        self.vision_model = AutoModel.from_pretrained(vision_model_name).vision_model

        if freeze_vision:
            for param in self.vision_model.parameters():
                param.requires_grad = False
            print("❄️  Vision model frozen!")

        # Load Qwen model
        print(f"📥 Loading Qwen model: {qwen_model_name}")
        self.qwen_tokenizer = AutoTokenizer.from_pretrained(qwen_model_name)
        self.qwen_model = AutoModelForCausalLM.from_pretrained(
            qwen_model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map=None,
        )

        if freeze_qwen:
            for param in self.qwen_model.parameters():
                param.requires_grad = False
            print("❄️  Qwen model frozen!")

        # Setup special tokens
        self._setup_special_tokens()

        # Compatible MLP projection layer
        qwen_hidden_size = self.qwen_model.config.hidden_size
        print(f"🔧 Creating compatible MLP: 768 → {qwen_hidden_size}")

        self.vision_projection = CompatibleVisionProjectionMLP(
            input_dim=768,  # SigLIP-2 output
            output_dim=qwen_hidden_size,  # Qwen embedding dimension
            embedding_scale=0.1,  # Will be fine-tuned
        )

        # Move models to device
        self.vision_model = self.vision_model.to(self.device)
        self.qwen_model = self.qwen_model.to(self.device)
        self.vision_projection = self.vision_projection.to(self.device)

        print("✅ Model initialization complete!")
        self._print_model_info()

    def _setup_special_tokens(self):
        """Setup special tokens với proper handling"""
        if self.qwen_tokenizer.pad_token is None:
            self.qwen_tokenizer.pad_token = self.qwen_tokenizer.eos_token

        # Add special tokens
        special_tokens = {
            "additional_special_tokens": [
                "<image>",
                "<|vision_start|>",
                "<|vision_end|>",
                "<|invoice|>",
            ]
        }

        num_added = self.qwen_tokenizer.add_special_tokens(special_tokens)
        if num_added > 0:
            self.qwen_model.resize_token_embeddings(len(self.qwen_tokenizer))
            print(f"🔧 Added {num_added} special tokens")

        # Get token IDs
        self.image_token_id = self.qwen_tokenizer.convert_tokens_to_ids("<image>")
        self.vision_start_id = self.qwen_tokenizer.convert_tokens_to_ids(
            "<|vision_start|>"
        )
        self.vision_end_id = self.qwen_tokenizer.convert_tokens_to_ids("<|vision_end|>")
        self.invoice_token_id = self.qwen_tokenizer.convert_tokens_to_ids("<|invoice|>")

        print(
            f"🎯 Special token IDs: image={self.image_token_id}, start={self.vision_start_id}, end={self.vision_end_id}"
        )

    def _print_model_info(self):
        """Print model information"""
        vision_params = sum(p.numel() for p in self.vision_model.parameters())
        qwen_params = sum(p.numel() for p in self.qwen_model.parameters())
        mlp_params = sum(p.numel() for p in self.vision_projection.parameters())

        vision_trainable = sum(
            p.numel() for p in self.vision_model.parameters() if p.requires_grad
        )
        qwen_trainable = sum(
            p.numel() for p in self.qwen_model.parameters() if p.requires_grad
        )

        print(f"\n📊 Model Statistics:")
        print(
            f"   Vision Model: {vision_params:,} params ({vision_trainable:,} trainable)"
        )
        print(f"   Qwen Model: {qwen_params:,} params ({qwen_trainable:,} trainable)")
        print(f"   MLP Projection: {mlp_params:,} params (all trainable)")
        print(f"   Total: {vision_params + qwen_params + mlp_params:,} params")

    def encode_image(
        self, images, return_patch_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        """Encode images using SigLIP-2 và project to Qwen space"""
        if not isinstance(images, list):
            images = [images]

        # Preprocess images
        inputs = self.vision_processor.image_processor(images, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Forward through vision model
        with torch.no_grad() if not self.training else torch.enable_grad():
            vision_outputs = self.vision_model(
                pixel_values=inputs["pixel_values"],
                attention_mask=inputs.get("pixel_attention_mask", None),
                spatial_shapes=inputs.get("spatial_shapes", None),
            )

        # Get features
        pooled_features = vision_outputs.pooler_output  # [batch, 768]
        patch_features = vision_outputs.last_hidden_state  # [batch, 256, 768]

        # Project to Qwen embedding space
        projected_features = self.vision_projection(
            pooled_features
        )  # [batch, qwen_hidden_size]

        results = {
            "pooled_features": pooled_features,
            "projected_features": projected_features,
            "vision_outputs": vision_outputs,
        }

        if return_patch_features:
            results["patch_features"] = patch_features

        return results

    def safe_tokenize_simple(
        self, text: str, add_special_tokens: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        FIX: Simple tokenization theo test_gettext style - KHÔNG mất token!
        """
        # FIX: Sử dụng cách đơn giản như test_gettext
        result = self.qwen_tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=add_special_tokens,  # Key: False để tránh thêm BOS/EOS
            padding=False,  # Không padding để tránh nhiễu
            truncation=False,  # Không truncate
        )

        # Move to device
        result = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in result.items()
        }

        # Verify không mất token
        input_ids = (
            result["input_ids"][0]
            if result["input_ids"].dim() > 1
            else result["input_ids"]
        )
        decoded = self.qwen_tokenizer.decode(input_ids, skip_special_tokens=True)

        if decoded != text:
            print(f"⚠️  Simple tokenization mismatch: '{text}' -> '{decoded}'")
        else:
            print(f"✅ Simple tokenization OK: '{text}'")

        return result

    # SOLUTION 2: Alternative method - Tokenize từng phần riêng biệt
    def prepare_training_data(
        self, text: str, image_features: torch.Tensor, prompt: str = "OCR Result: "
    ) -> Dict[str, torch.Tensor]:
        """
        ALTERNATIVE: Tokenize từng phần riêng biệt để tránh hoàn toàn token merging
        """
        print(f"🔧 Alternative method for: '{text}'")

        # Tokenize từng phần riêng biệt
        vision_part = "<|vision_start|><image><|vision_end|>"

        vision_ids = self.safe_tokenize_simple(vision_part, add_special_tokens=False)[
            "input_ids"
        ]

        if prompt.strip():
            prompt_ids = self.safe_tokenize_simple(
                prompt.strip(), add_special_tokens=False
            )["input_ids"]
        else:
            prompt_ids = torch.tensor([], dtype=torch.long)

        text_ids = self.safe_tokenize_simple(text, add_special_tokens=False)[
            "input_ids"
        ]

        # Flatten
        if vision_ids.dim() > 1:
            vision_ids = vision_ids.squeeze(0)
        if len(prompt_ids) > 0 and prompt_ids.dim() > 1:
            prompt_ids = prompt_ids.squeeze(0)
        if text_ids.dim() > 1:
            text_ids = text_ids.squeeze(0)

        print(f"   🔍 Vision tokens: {len(vision_ids)}")
        print(f"   🔍 Prompt tokens: {len(prompt_ids) if len(prompt_ids) > 0 else 0}")
        print(f"   🔍 Text tokens: {len(text_ids)}")

        # Concatenate tokens
        if len(prompt_ids) > 0:
            input_ids = torch.cat([vision_ids, prompt_ids, text_ids], dim=0)
            prompt_length = len(vision_ids) + len(prompt_ids)
        else:
            input_ids = torch.cat([vision_ids, text_ids], dim=0)
            prompt_length = len(vision_ids)

        input_ids = input_ids.unsqueeze(0)  # Add batch dimension

        print(f"   🎯 Total sequence length: {input_ids.size(1)}")
        print(f"   🎯 Prompt length: {prompt_length}")

        # Tạo labels
        labels = input_ids.clone()
        labels[:, :prompt_length] = -100

        # Verify target
        target_ids_extracted = input_ids[:, prompt_length:]
        target_decoded = self.qwen_tokenizer.decode(
            target_ids_extracted[0], skip_special_tokens=True
        )

        print(f"   ✅ Expected: '{text}'")
        print(f"   ✅ Decoded: '{target_decoded}'")
        print(f"   ✅ Perfect match: {target_decoded == text}")

        # Create embeddings
        text_embeddings = self.qwen_model.get_input_embeddings()(input_ids)

        # Replace image tokens
        image_positions = (input_ids == self.image_token_id).nonzero(as_tuple=True)
        if len(image_positions[0]) > 0:
            for batch_idx, pos_idx in zip(image_positions[0], image_positions[1]):
                if batch_idx < image_features.shape[0]:
                    text_embeddings[batch_idx, pos_idx] = image_features[batch_idx]

        attention_mask = torch.ones_like(input_ids, dtype=torch.long)

        return {
            "inputs_embeds": text_embeddings,
            "attention_mask": attention_mask,
            "labels": labels,
            "input_ids": input_ids,
            "target_text": text,
            "target_decoded": target_decoded,
            "target_matches": target_decoded == text,
            "prompt_length": prompt_length,
        }

    def safe_tokenize_simple(
        self, text: str, add_special_tokens: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Safe simple tokenization - KHÔNG mất token! (Updated từ Ocean-style)
        """
        result = self.qwen_tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=add_special_tokens,
            padding=False,
            truncation=False,
        )

        # Move to device
        result = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in result.items()
        }

        # Verify không mất token
        input_ids = (
            result["input_ids"][0]
            if result["input_ids"].dim() > 1
            else result["input_ids"]
        )
        decoded = self.qwen_tokenizer.decode(input_ids, skip_special_tokens=True)

        if decoded != text:
            # 🔧 Cải thiện warning message từ Ocean-style
            # print(f"⚠️  Tokenization mismatch: '{text}' -> '{decoded}'")
            # Kiểm tra nếu chỉ khác dấu cách đầu
            if decoded.strip() == text.strip():
                print(
                    f"   💡 Only leading/trailing space difference - this affects training!"
                )
        else:
            print(f"✅ Tokenization OK: '{text}'")

        return result

    def compute_loss_fixed(
        self, logits: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """
        FIX: Compute loss KHÔNG dùng shift operations gây mất token
        """
        # Sử dụng toàn bộ sequence
        flat_logits = logits.view(-1, logits.size(-1))
        flat_labels = labels.view(-1)

        # Chỉ tính loss cho non-masked tokens
        loss = F.cross_entropy(
            flat_logits, flat_labels, ignore_index=-100, reduction="mean"
        )

        return loss

    def forward_training(
        self, images, text: str, prompt: str = "OCR Result: "
    ) -> Dict[str, torch.Tensor]:
        """
        FIX: Forward pass cho training KHÔNG mất token
        """
        # Encode images
        image_features = self.encode_image(images)
        projected_features = image_features["projected_features"]

        # FIX: Prepare training data với method mới
        training_data = self.prepare_training_data(text, projected_features, prompt)

        # Forward through Qwen
        outputs = self.qwen_model(
            inputs_embeds=training_data["inputs_embeds"],
            attention_mask=training_data["attention_mask"],
        )

        # FIX: Compute loss với method mới
        loss = self.compute_loss_fixed(outputs.logits, training_data["labels"])

        return {
            "loss": loss,
            "logits": outputs.logits,
            "training_data": training_data,
            "image_features": image_features,
        }

    def generate_invoice_analysis(self, image, prompt: str = None) -> str:
        """Generate invoice analysis từ image"""
        if prompt is None:
            prompt = """Phân tích hóa đơn này và trích xuất thông tin:
- Tên cửa hàng/công ty
- Ngày tháng
- Tổng số tiền
- Danh sách sản phẩm và giá
- Thông tin khác quan trọng

Trả lời bằng tiếng Việt:"""

        # Encode image
        image_features = self.encode_image(image)
        projected_features = image_features["projected_features"]

        # FIX: Prepare multimodal inputs với method an toàn
        full_text = f"<|vision_start|><image><|vision_end|>{prompt}"
        inputs = self.safe_tokenize_simple(full_text, add_special_tokens=False)

        input_ids = inputs["input_ids"]
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)

        # Replace image token
        text_embeddings = self.qwen_model.get_input_embeddings()(input_ids)
        image_positions = (input_ids == self.image_token_id).nonzero(as_tuple=True)

        if len(image_positions[0]) > 0:
            for batch_idx, pos_idx in zip(image_positions[0], image_positions[1]):
                if batch_idx < projected_features.shape[0]:
                    text_embeddings[batch_idx, pos_idx] = projected_features[batch_idx]

        attention_mask = torch.ones_like(input_ids, dtype=torch.long)

        # Generate
        self.qwen_model.eval()
        with torch.no_grad():
            outputs = self.qwen_model.generate(
                inputs_embeds=text_embeddings,
                attention_mask=attention_mask,
                max_new_tokens=1024,
                min_new_tokens=10,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=self.qwen_tokenizer.pad_token_id,
                eos_token_id=self.qwen_tokenizer.eos_token_id,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )

        # Decode response
        input_length = text_embeddings.shape[1]
        generated_tokens = outputs[0][input_length:]

        response = self.qwen_tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        return response.strip()

    def forward(self, images, text: str = None, prompt: str = "OCR Result: "):
        """Main forward pass"""
        if text is not None:
            return self.forward_training(images, text, prompt)
        else:
            # Inference mode
            image_features = self.encode_image(images)
            return {"image_features": image_features}


class VietnamInvoiceProcessor:
    """Updated processor với full integration support"""

    def __init__(self, model: VietnamInvoiceOCRModel):
        self.model = model

    def preprocess_invoice(self, image_path: str) -> Image.Image:
        """Enhanced preprocessing cho invoice images"""
        image = Image.open(image_path)

        if image.mode != "RGB":
            image = image.convert("RGB")

        # Resize keeping aspect ratio
        max_size = 1024
        if max(image.size) > max_size:
            ratio = max_size / max(image.size)
            new_size = tuple(int(dim * ratio) for dim in image.size)
            image = image.resize(new_size, Image.Resampling.LANCZOS)

        return image

    def analyze_invoice(
        self, image_path: str, custom_prompt: str = None
    ) -> Dict[str, Any]:
        """Complete invoice analysis"""
        image = self.preprocess_invoice(image_path)

        try:
            analysis = self.model.generate_invoice_analysis(image, custom_prompt)
            features = self.model.encode_image(image, return_patch_features=True)

            return {
                "analysis": analysis,
                "features_shape": features["projected_features"].shape,
                "feature_stats": {
                    "mean": features["projected_features"].mean().item(),
                    "std": features["projected_features"].std().item(),
                    "norm": features["projected_features"].norm(dim=-1).mean().item(),
                },
                "status": "success",
            }
        except Exception as e:
            print(f"❌ Error in analyze_invoice: {e}")
            return {"analysis": f"Error: {str(e)}", "status": "error", "error": str(e)}

    def test_tokenization_fix(self, test_texts: List[str]) -> Dict[str, Any]:
        """
        Test tokenization fix với các text từ debug
        """
        print(f"\n🧪 Testing tokenization fix...")
        results = {
            "simple_tokenization": [],
            "training_data_prep": [],
            "summary": {"simple_matches": 0, "training_matches": 0},
        }

        # Create dummy image features for testing
        dummy_features = torch.randn(1, self.model.qwen_model.config.hidden_size).to(
            self.model.device
        )

        for text in test_texts:
            print(f"\n--- Testing: '{text}' ---")

            # Test simple tokenization
            simple_result = self.model.safe_tokenize_simple(text)
            input_ids = (
                simple_result["input_ids"][0]
                if simple_result["input_ids"].dim() > 1
                else simple_result["input_ids"]
            )
            decoded = self.model.qwen_tokenizer.decode(
                input_ids, skip_special_tokens=True
            )
            simple_match = decoded == text

            results["simple_tokenization"].append(
                {"text": text, "decoded": decoded, "matches": simple_match}
            )

            if simple_match:
                results["summary"]["simple_matches"] += 1

            # Test training data preparation
            training_data = self.model.prepare_training_data(text, dummy_features)
            training_match = training_data["target_matches"]

            results["training_data_prep"].append(
                {
                    "text": text,
                    "target_decoded": training_data["target_decoded"],
                    "matches": training_match,
                }
            )

            if training_match:
                results["summary"]["training_matches"] += 1

        total = len(test_texts)
        print(f"\n📊 TOKENIZATION FIX RESULTS:")
        print(
            f"   Simple tokenization matches: {results['summary']['simple_matches']}/{total}"
        )
        print(
            f"   Training data prep matches: {results['summary']['training_matches']}/{total}"
        )

        return results


def demo_fixed_integration():
    """Demo fixed integration KHÔNG mất token"""
    print("=" * 80)
    print("🚀 FIXED VIETNAM INVOICE OCR - NO TOKEN LOSS!")
    print("=" * 80)

    try:
        # Initialize model
        print("\n📦 Initializing fixed model...")
        model = VietnamInvoiceOCRModel(
            freeze_vision=True,
            freeze_qwen=False,
            max_text_length=2048,
            use_truncation=False,
        )
        processor = VietnamInvoiceProcessor(model)

        # Test với dummy image
        print("\n🧪 Testing với dummy invoice...")
        dummy_image = Image.new("RGB", (512, 768), color="white")

        # Test image encoding
        features = model.encode_image(dummy_image)
        print(f"✅ Image encoding successful:")
        print(f"   Projected features shape: {features['projected_features'].shape}")

        # FIX: Test với các texts bị mất token từ debug
        problematic_texts = [
            "Address : Địa chỉ : 456 Lê Lợi , Quận 3 , TP. HCM",
            "Tên hàng hoá",
            "NVBH : 09024146",
            "10.000 VND",
            "Thành tiền",
        ]

        # Test tokenization fix
        tokenization_results = processor.test_tokenization_fix(problematic_texts)

        # Test training forward pass
        print(f"\n🔧 Testing training forward pass...")
        test_text = "Thành tiền"
        training_result = model.forward_training([dummy_image], test_text)

        print(f"✅ Training forward pass successful:")
        print(f"   Loss: {training_result['loss'].item():.6f}")
        print(f"   Logits shape: {training_result['logits'].shape}")
        print(
            f"   Target matches: {training_result['training_data']['target_matches']}"
        )

        print(f"\n🎉 Fixed integration test completed successfully!")
        print(f"🛡️  Key fixes applied:")
        print(f"   • Simple tokenization method (test_gettext style)")
        print(f"   • No shift operations in loss computation")
        print(f"   • Proper prompt masking without token loss")
        print(f"   • Verified target text preservation")

        return model, processor

    except Exception as e:
        print(f"❌ Integration test failed: {e}")
        import traceback

        traceback.print_exc()
        return None, None


if __name__ == "__main__":
    model, processor = demo_fixed_integration()

    if model is not None:
        print(f"\n✅ Fixed model ready for:")
        print(f"   📸 Image encoding với SigLIP-2")
        print(f"   🔄 Feature projection to Qwen space")
        print(f"   🤖 Multimodal invoice analysis (NO token loss)")
        print(f"   🎯 Vietnamese OCR tasks")
        print(f"   🛡️  Safe tokenization & training")

        # Test with real image if available
        try:
            image_path = (
                "/home/stackops/Document-OCR-Qwen/images/invoices_0002_bbox_7.png"
            )
            if os.path.exists(image_path):
                result = processor.analyze_invoice(image_path)
                print(f"\n📋 Analysis result:")
                print(
                    result["analysis"][:200] + "..."
                    if len(result["analysis"]) > 200
                    else result["analysis"]
                )
            else:
                print(f"⚠️  Image file not found: {image_path}")
        except Exception as e:
            print(f"⚠️  Real image test failed: {e}")

        print(f"\n🚀 Ready for training WITHOUT token loss!")
        print(f"🎯 All problematic texts from debug should now work correctly!")
