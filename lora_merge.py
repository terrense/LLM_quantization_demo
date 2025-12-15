import torch
from peft import PeftModel
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer


# ===================== Configuration Parameters =====================
BASE_MODEL_PATH = "/data/gsj/models/Qwen2.5-VL-32B-Instruct"    # Base model path
LORA_MODEL_PATH = "/data/gsj/test/lora-checkpoint"              # LoRA fine-tuned model path
MERGED_MODEL_PATH = "/data/gsj/test/lora-merge"                 # Merged model save path

# ===================== Load Base Model =====================
# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL_PATH,
    trust_remote_code=True,  # Custom models need this enabled
    padding_side="right",    # Avoid warnings during inference
    use_fast=False           # Some models need fast tokenizer disabled
)
tokenizer.pad_token = tokenizer.eos_token  # Ensure pad_token exists

# Load base model
base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE_MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="cuda",
    trust_remote_code=True,
    low_cpu_mem_usage=True
)

# ===================== Load and Merge LoRA Weights =====================
# Load LoRA adapter and merge into base model
merged_model = PeftModel.from_pretrained(base_model, LORA_MODEL_PATH)
merged_model = merged_model.merge_and_unload()  # Core: merge LoRA weights and unload adapter

# ===================== Save Merged Model =====================
merged_model.save_pretrained(
    MERGED_MODEL_PATH,
    safe_serialization=True,  # Safe serialization, compatible with different versions
    max_shard_size="5GB"      # Shard saving (optional for large models, if exceeding single file size limit)
)
tokenizer.save_pretrained(MERGED_MODEL_PATH)

print(f"Merge completed! Model saved to {MERGED_MODEL_PATH}")