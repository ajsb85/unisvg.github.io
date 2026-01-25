# 🗺️ Project Roadmap: From Cloud Training to Local CPU Deployment

This roadmap outlines the complete workflow for fine-tuning the **UniSVG** model on Alibaba Cloud and subsequently deploying the trained model on a local CPU machine.

---

## 🚩 Phase 1: Fine-Tuning on Alibaba Cloud

**Goal:** Adapt the Qwen2.5-VL model to the UniSVG dataset using powerful GPU resources.

1.  **Setup Environment:**
    *   Provision a PAI-DSW instance (NVIDIA A10/V100).
    *   Install dependencies and prepare data (see `README_AliCloud_Training.md`).
2.  **Execute Training:**
    *   Run `train.sh` to fine-tune the model.
    *   **Artifacts Created:** Checkpoints containing the model weights (or LoRA adapters) will be saved in the `output_model/` directory.
3.  **Validation:**
    *   Run `infer.py` and `evaluation.py` *on the cloud instance* first to verify the model's performance on a small test set.

---

## 📦 Phase 2: Model Export & Retrieval

**Goal:** Transfer the trained model artifacts from the cloud to your local machine.

1.  **Merge Weights (If using LoRA):**
    *   If you used LoRA/QLoRA, you have "adapter weights" (small) that need to be merged with the base model.
    *   Use the `export_model.py` script (provided by LLaMA-Factory) to merge them into a single, standalone model.
    ```bash
    # Example command (run on Cloud)
    llamafactory-cli export \
        --model_name_or_path Qwen/Qwen2-VL-2B-Instruct \
        --adapter_name_or_path output_model/checkpoint-final \
        --template qwen2_vl \
        --export_dir output_model_merged \
        --export_legacy_format False
    ```
2.  **Compress & Download:**
    *   Compress the `output_model` (or `output_model_merged`) folder:
        ```bash
        tar -czvf my_unisvg_model.tar.gz output_model_merged/
        ```
    *   Download `my_unisvg_model.tar.gz` to your local machine (using `scp`, FTP, or OSS).

---

## 🖥️ Phase 3: Local CPU Deployment

**Goal:** Run the heavy model efficiently on your local CPU hardware.

### Option A: Direct Inference (Easiest, Slower)
*   **Requirement:** Sufficient RAM (approx. 16GB for 7B model in FP16, or 6GB for 2B model).
*   **Action:**
    1.  Unzip the model locally.
    2.  Update `infer.py` to point to your local model path:
        ```python
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            "/home/user/models/my_unisvg_model",  # <--- Update this path
            torch_dtype=torch.float32,
            device_map="cpu"
        )
        ```
    3.  Run `python infer.py`.

### Option B: Quantization (Faster, Lower RAM)
To make the model run significantly faster on CPU, verify if `llama.cpp` or `AutoGPTQ` supports the specific architecture.
*   **Action:** Convert the model to **GGUF** format (for llama.cpp) or **AWQ/GPTQ** (for Python).
*   **Tools:** `llama.cpp` `quantize` tool.

---

## 🔄 Phase 4: Integration & Usage

**Goal:** Use the trained model in your daily workflow.

1.  **Update Configuration:**
    *   Modify `infer.py` to accept command-line arguments for model paths, allowing you to switch between the Base Model and your Fine-Tuned Model easily.
2.  **Application Integration:**
    *   Build a simple CLI or Web UI (using Gradio) that loads your local model and accepts SVG generation prompts.

---

## 📅 Summary Checklist

- [ ] **Cloud:** Train model successfully.
- [ ] **Cloud:** Merge LoRA weights (if applicable).
- [ ] **Transfer:** Download merged model to local machine.
- [ ] **Local:** Verify `infer.py` runs with the new model path.
- [ ] **Local:** (Optional) Quantize to GGUF for real-time CPU performance.
