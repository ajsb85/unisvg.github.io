# ☁️ Fine-tuning UniSVG on Alibaba Cloud

This guide provides step-by-step instructions for fine-tuning the **UniSVG** model using **Alibaba Cloud Platform for AI (PAI)**. We recommend using **PAI-DSW (Data Science Workshop)** for an interactive development experience or **ECS (Elastic Compute Service)** with GPU instances.

---

## 📋 Prerequisites

1.  **Alibaba Cloud Account**: Ensure you have a valid account.
2.  **GPU Instance**:
    *   **Recommended**: NVIDIA A10 (24GB), V100 (32GB), or A100 (80GB).
    *   **Minimum**: NVIDIA RTX 3090 / 4090 equivalent (24GB VRAM) is required for Qwen2-VL-2B/7B fine-tuning.
    *   **Disk Space**: At least 100GB of system/data disk (for dataset and checkpoints).

---

## 🚀 Step 1: Environment Setup

### 1. Create a PAI-DSW Instance
1.  Log in to the [Alibaba Cloud Console](https://home.console.aliyun.com/).
2.  Navigate to **PAI (Platform for AI) > DSW**.
3.  Click **Create Instance**.
4.  **Select Resource**:
    *   **GPU Spec**: `ecs.gn7i-c8g1.2xlarge` (NVIDIA A10) or better.
    *   **Image**: Select a **PyTorch** image (e.g., `PyTorch 2.1` or later, Python 3.10+, CUDA 12.x).
5.  Launch the instance and open the **Terminal**.

### 2. Clone the Repository
```bash
git clone https://github.com/Ryanlijinke/unisvg.github.io.git
cd unisvg.github.io
```

### 3. Install Dependencies
Install the required Python packages for both the project and the training framework (LLaMA-Factory).

```bash
# Create and activate a virtual environment (Recommended)
python -m venv venv
source venv/bin/activate

# Install project requirements
pip install -r train/qwen25_llama32/LLaMA-Factory/requirements.txt

# Install DeepSpeed (required for training)
pip install deepspeed
```

---

## 📦 Step 2: Data Preparation

### 1. Download the Dataset
Download the full **UniSVG** dataset from Hugging Face. You may need to install `huggingface_hub`:

```bash
pip install huggingface_hub
huggingface-cli download lili24/UniSVG --repo-type dataset --local-dir data/UniSVG
```

### 2. Convert Dataset Format
Convert the raw UniSVG data into the LLaMA-Factory compatible format (`sharegpt` format).

1.  Open `utils/transfer_to_llama_factory.py`.
2.  Update the `input_file_path` to point to your downloaded dataset (e.g., `data/UniSVG/train.json`).
3.  Run the script:

```bash
python utils/transfer_to_llama_factory.py
```

This will generate `llama_UniSVG_train.json`.

### 3. Organize Data Files
Move the generated JSON file to the LLaMA-Factory data directory so the training script can find it.

```bash
mv llama_UniSVG_train.json train/qwen25_llama32/LLaMA-Factory/data/
```

*Note: The dataset configuration is already registered in `train/qwen25_llama32/LLaMA-Factory/data/dataset_info.json` under the key `"unisvg"`.*

---

## 🛠️ Step 3: Fine-tuning

We use `Deepspeed` + `LLaMA-Factory` for efficient fine-tuning.

### 1. Configure Training Script
The main training script is located at `train/qwen25_llama32/train.sh`.

You may want to edit this file (`vim train/qwen25_llama32/train.sh`) to adjust:
*   `--model_name_or_path`: Change to `Qwen/Qwen2.5-VL-7B-Instruct` or `Qwen/Qwen2-VL-2B-Instruct` depending on your GPU VRAM.
*   `--per_device_train_batch_size`: Reduce to `1` or `2` if you encounter OOM (Out of Memory) errors.
*   `--gradient_accumulation_steps`: Increase this if you decrease the batch size to maintain effective batch size.

### 2. Start Training
Run the training script from the root directory:

```bash
bash train/qwen25_llama32/train.sh
```

### 3. Monitoring
*   Logs will be printed to the terminal.
*   Checkpoints will be saved to `output_model/` (or the path defined in `train.sh`).
*   To monitor GPU usage, run `nvidia-smi` in a separate terminal tab.

---

## 📊 Step 4: Evaluation & Inference

Once training is complete, you can test your fine-tuned model.

### 1. Run Inference
Edit `infer.py` to point to your newly trained model checkpoint path (e.g., `output_model/checkpoint-1000`).

```bash
python infer.py
```

### 2. Calculate Metrics
Run the evaluation script to generate SSIM, LPIPS, and text metrics.

```bash
python evaluation.py
```

---

## 💡 Troubleshooting on Alibaba Cloud

*   **CUDA Errors**: Ensure you selected a **GPU** image when creating the instance. Run `nvidia-smi` to verify drivers are loaded.
*   **Download Speed**: If huggingface is slow, consider setting the HF mirror environment variable:
    ```bash
    export HF_ENDPOINT=https://hf-mirror.com
    ```
*   **OOM (Out of Memory)**:
    *   Use **Flash Attention 2** if supported by your GPU (requires `pip install flash-attn`).
    *   Enable **DeepSpeed ZeRO-3** by ensuring the config file `examples/deepspeed/ds_z3_config.json` is used (default in `train.sh`).
    *   Use `Qwen2-VL-2B` instead of `7B` for smaller GPUs.

---
**Happy Training! 🚀**
