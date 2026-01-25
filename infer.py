import json
import os
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from tqdm import tqdm

# Single device (CPU or GPU)
device = torch.device("cpu")

def load_model_and_processor():
    print(f"Loading model on {device}...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2-VL-2B-Instruct",
        torch_dtype=torch.float32 if device.type == "cpu" else torch.bfloat16, 
        attn_implementation="eager",
        device_map=device
    )
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")
    return model, processor

def process_data(data_list, output_file_path):
    model, processor = load_model_and_processor()
    model.eval()
    results = []
    
    for data in tqdm(data_list, desc="Processing"):
        q_text = data['q_text']
        messages = [{"role": "user", "content": [{"type": "text", "text": q_text}]}]

        image_path = data.get('image_path', None)
        if image_path:
             # Handle relative path from json
             if not os.path.isabs(image_path):
                 # Assuming images are in images/ relative to root
                 candidate_path = os.path.join(os.getcwd(), 'images', image_path)
                 if os.path.exists(candidate_path):
                     image_path = candidate_path
                 else:
                     # Try current dir
                     if os.path.exists(image_path):
                         pass # keep as is
                     else:
                         print(f"Image not found: {image_path} or {candidate_path}")
                         image_path = None
             
             if image_path:
                messages[0]['content'].insert(0, {"type": "image", "image": image_path, "max_pixels": 1000000})

        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        
        inputs = inputs.to(device)
        
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs, 
                max_new_tokens=128,              
                temperature=0.7,
                top_p=0.9,
                do_sample=True 
            )
        
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        print(f"Output: {output_text[0]}")
        data['model_answer'] = output_text[0]
        results.append(data)

    os.makedirs(os.path.dirname(output_file_path) or '.', exist_ok=True)
    with open(output_file_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {output_file_path}")

def main():
    with open('test_dummy.json', 'r') as f:
        test_data = json.load(f)

    output_file_path = 'inference_results.json'
    process_data(test_data, output_file_path)

if __name__ == "__main__":
    main()