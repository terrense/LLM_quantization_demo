# LLM_quantization_demo
a small demo to feel quantization technology for LLM


# LLM Quantization Demo

A comprehensive demonstration of Large Language Model quantization techniques using Qwen2.5-VL, including model quantization, LoRA fine-tuning merge, and batch image analysis for facial symptom recognition.

## Overview

This project showcases three key aspects of LLM optimization and deployment:

1. **Model Quantization** - Reducing model size and improving inference speed using GPTQ and SmoothQuant techniques
2. **LoRA Merge** - Merging LoRA (Low-Rank Adaptation) fine-tuned weights back into the base model
3. **Batch Image Analysis** - Efficient parallel processing for computer vision tasks with quantized models

## Features

- **Advanced Quantization**: Implements W8A8 quantization using GPTQ and SmoothQuant modifiers
- **Vision-Language Model Support**: Specifically designed for Qwen2.5-VL multimodal models
- **Parallel Processing**: Multi-threaded batch analysis with configurable worker pools
- **Comprehensive Evaluation**: Detailed accuracy metrics and performance benchmarking
- **Production Ready**: Includes error handling, progress tracking, and result serialization

## Files Description

### `quant.py`
Main quantization script that:
- Loads images from multiple folders for calibration
- Preprocesses and tokenizes vision-language data
- Applies quantization recipes (SmoothQuant + GPTQ)
- Saves the quantized model for deployment

### `lora_merge.py`
LoRA weight merging utility that:
- Loads base model and LoRA checkpoint
- Merges LoRA adapters into the base model
- Saves the merged model with proper serialization

### `test_batch_image_analysis.py`
Batch evaluation framework that:
- Processes multiple images in parallel
- Evaluates facial symptom recognition accuracy
- Generates comprehensive performance reports
- Supports configurable compression and worker settings

## Requirements

```bash
pip install torch transformers datasets
pip install qwen-vl-utils llmcompressor
pip install peft pillow
```

## Usage

### 1. Model Quantization

```bash
python quant.py
```

Configure paths in the script:
- `MODEL_PATH`: Path to base Qwen2.5-VL model
- `QUANT_PATH`: Output directory for quantized model
- `IMAGE_PATH`: Directory containing calibration images

### 2. LoRA Merge

```bash
python lora_merge.py
```

Update configuration:
- `BASE_MODEL_PATH`: Base model directory
- `LORA_MODEL_PATH`: LoRA checkpoint directory
- `MERGED_MODEL_PATH`: Output directory for merged model

### 3. Batch Analysis

```bash
python test_batch_image_analysis.py --max_workers 16 --eval_json data.json
```

Options:
- `--enable_compression`: Enable image compression
- `--max_workers`: Number of parallel workers (default: 16)
- `--eval_json`: Test dataset JSON file
- `--data_path_prefix`: Image path prefix
- `--output_file`: Results output file

## Model Architecture

The project targets **Qwen2.5-VL-32B-Instruct**, a state-of-the-art vision-language model capable of:
- Multi-modal understanding (text + images)
- Facial symptom recognition
- JSON-structured output generation

## Quantization Strategy

- **SmoothQuant**: Smoothing strength of 0.8 for activation quantization
- **GPTQ**: W8A8 scheme targeting Linear layers
- **Exclusions**: Preserves precision for language model head and visual components
- **Sequential Processing**: Processes Qwen2_5_VLDecoderLayer sequentially for memory efficiency

## Performance Metrics

The batch analyzer evaluates:
- **Pain Status Recognition**: Binary classification (pain/no_pain)
- **Facial Asymmetry Detection**: Identifies facial irregularities
- **Gender Classification**: Binary gender recognition
- **Exact Match Rate**: All three predictions correct
- **Processing Speed**: Images per second throughput

## Technical Highlights

- **Memory Efficient**: Uses sequential quantization and data streaming
- **Robust Error Handling**: Graceful failure recovery and detailed logging
- **Scalable Architecture**: Configurable parallelism and batch processing
- **Production Ready**: Comprehensive logging and result serialization

## Applications

This framework is suitable for:
- Medical AI applications requiring model compression
- Edge deployment of vision-language models
- Batch processing of medical imaging data
- Research in model quantization techniques

## License

MIT License - Feel free to use and modify for your projects.

## Contributing

Contributions welcome! Please feel free to submit pull requests or open issues for improvements.
