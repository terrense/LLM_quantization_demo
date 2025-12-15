import base64
import random
from io import BytesIO
from PIL import Image
from pathlib import Path

import torch
from datasets import Dataset
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.modifiers.smoothquant import SmoothQuantModifier


MODEL_PATH = "/data/gsj/models/Qwen2.5-VL-32B-Instruct"
QUANT_PATH = "/data/gsj/test/quant/Qwen2.5-VL-32B-w8a8"

IMAGE_PATH = "/data/gsj/data/data_pain_all/"

IMAGE_FOLDERS = {
    f"{IMAGE_PATH}/Pain_mild": 10,
    f"{IMAGE_PATH}/Pain_moderate": 10,
    f"{IMAGE_PATH}/Pain_none": 10,
    f"{IMAGE_PATH}/Pain_severe": 10,
}

NUM_CALIBRATION_SAMPLES = 40
MAX_SEQUENCE_LENGTH = 2048

PROMPT_FACE_FUSED  = """You are an expert in facial symptom recognition. 
Analyze the image and output a JSON object with the following keys:

- "pain_status": one of ["no_pain", "pain"]  
- "facial_asymmetry": one of ["facial_asymmetry", "none"]  (mouth crooked or eyes squinting)  
- "gender": one of ["man", "woman"]  

Use this format:
{
  "pain_status": "...",
  "facial_asymmetry": "...",
  "gender": "..."
}
"""


def load_images_from_folders(folder_config):
    """
    Load images from specified folders and return a processed dataset list.

    Args:
        folder_config (dict): Keys are folder paths, values are the number of images to read.

    Returns:
        list: A list of dictionaries, each containing 'image' (PIL.Image object) and 'image_path' (path string).
    """
    dataset = []
    supported_formats = ('.png', '.jpg')

    print(f"Starting to load images from {len(folder_config)} folders...")
    
    for folder_path, max_count in folder_config.items():
        folder = Path(folder_path)
        if not folder.is_dir():
            print(f"Warning: Folder '{folder_path}' does not exist, skipped.")
            continue

        print(f"Processing folder: '{folder_path}', planning to read {max_count} images...")
        
        # Get all image file paths with supported formats in the folder
        image_paths = sorted([p for p in folder.iterdir() if p.suffix.lower() in supported_formats])
        
        if not image_paths:
            print(f"Warning: No supported image files found in folder '{folder_path}', skipped.")
            continue

        # The actual number to read is the smaller of planned count and available count
        actual_count = min(max_count, len(image_paths))
        
        for img_path in image_paths[:actual_count]:
            try:
                # Open image and convert to RGB mode to ensure consistent channels
                with Image.open(img_path).convert("RGB") as img:
                    # Store PIL Image object in the list
                    dataset.append({'image': img.copy(), 'image_path': str(img_path)})
            except Exception as e:
                print(f"Error: Unable to open or process image '{img_path}': {e}")
                continue
        
        print(f"  -> Successfully loaded {actual_count} images.")

    print(f"Data loading completed! Total loaded {len(dataset)} images.")
    
    if len(dataset) == 0:
        raise ValueError("Error: No images were successfully loaded from any folder, please check paths and file formats.")
        
    return dataset


model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_PATH, torch_dtype="auto")
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)

raw_ds = load_images_from_folders(IMAGE_FOLDERS)
random.seed(42)
random.shuffle(raw_ds)

if len(raw_ds) > NUM_CALIBRATION_SAMPLES:
    ds = raw_ds[:NUM_CALIBRATION_SAMPLES]
else:
    ds = raw_ds
ds = Dataset.from_list(ds)


def preprocess_and_tokenize(example):
    """
    Preprocess custom dataset
    """
    # preprocess
    buffered = BytesIO()
    example["image"].save(buffered, format="PNG")
    encoded_image = base64.b64encode(buffered.getvalue())
    encoded_image_text = encoded_image.decode("utf-8")
    base64_qwen = f"data:image;base64,{encoded_image_text}"
    
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": base64_qwen},
                {"type": "text", "text": PROMPT_FACE_FUSED},
            ],
        }
    ]
    
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)

    # tokenize
    return processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=False,
        max_length=MAX_SEQUENCE_LENGTH,
        truncation=False,
    )


print("Starting preprocessing and tokenization of loaded images...")
processed_ds = ds.map(preprocess_and_tokenize, remove_columns=ds.column_names)
print("Preprocessing completed!")


def data_collator(batch):
    assert len(batch) == 1
    return {key: torch.tensor(value) for key, value in batch[0].items()}


# recipe = [
#     AWQModifier(
#         targets="Linear",
#         scheme="W4A16",
#         ignore=["lm_head", "re:visual.*", "re:model.visual.*"],
#     ),
# ]

recipe = [
    SmoothQuantModifier(smoothing_strength=0.8),
    GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head", "re:visual.*", "re:model.visual.*"]),
]


print("Starting oneshot quantization...")
oneshot(
    model=model,
    tokenizer=processor.tokenizer,
    dataset=processed_ds,
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
    trust_remote_code_model=True,
    data_collator=data_collator,
    sequential_targets=["Qwen2_5_VLDecoderLayer"],
    output_dir=QUANT_PATH
)
print("Quantization completed!")