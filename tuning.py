import os
from dotenv import load_dotenv

load_dotenv()

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
HF_TOKEN = os.getenv("HF_TOKEN")
REPO_NAME = "MapIhs/Harara-1B-GGUF"

from unsloth import FastLanguageModel
import torch
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset


BASE_DIR = os.getcwd()

print("Downloading Model")
max_seq_length = 2048
FOLDER_CACHE = os.path.join(BASE_DIR, "models")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Llama-3.2-1B-Instruct",
    max_seq_length = max_seq_length,
    dtype = None,
    load_in_4bit = True,
    cache_dir = FOLDER_CACHE,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)

print("Read datased")

data_path = ""
dataset = load_dataset("json", data_files=data_path, split="train")

alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""

EOS_TOKEN = tokenizer.eos_token
def formatting_prompts_func(examples):
    instructions = examples["instruction"]
    inputs       = examples["input"]
    outputs      = examples["output"]
    texts = []
    for instruction, input, output in zip(instructions, inputs, outputs):
        text = alpaca_prompt.format(instruction, input, output) + EOS_TOKEN
        texts.append(text)
    return { "text" : texts, }

dataset = dataset.map(formatting_prompts_func, batched = True)

print("Training")
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 2,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = 300,
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 10,
        optim = "adamw_8bit",
        output_dir = os.path.join(BASE_DIR, "outputs"),
        seed = 3407,
    ),
)
trainer.train()

print("\nDone")
try:
    print("Push To GGUF")
    model.push_to_hub_gguf(
        REPO_NAME,
        tokenizer,
        quantization_method = "q4_k_m",
        token = HF_TOKEN,
    )
    
    # output_save = os.path.join(BASE_DIR, "harara")
    # model.save_pretrained_gguf(output_save, tokenizer, quantization_method = "q4_k_m")
    print("done saving")
    
except Exception as e:
    # mentah_dir = os.path.join(BASE_DIR, "harara_mentah")
    # model.save_pretrained_merged(mentah_dir, tokenizer, save_method = "merged_16bit")

    # llama_cpp_dir = os.path.join(BASE_DIR, "llama.cpp")
    # if not os.path.exists(llama_cpp_dir):
    #     print("download llama")
    #     os.system(f"git clone https://github.com/ggerganov/llama.cpp {llama_cpp_dir}")
    #     os.system(f"pip install -r {llama_cpp_dir}/requirements.txt")

    # script_konversi = os.path.join(llama_cpp_dir, "convert_hf_to_gguf.py")
    # file_output = os.path.join(BASE_DIR, "harara.gguf")
    # cmd = f"python {script_konversi} {mentah_dir} --outfile {file_output} --outtype f16"
    
    # print("Convert go gguf")
    # os.system(cmd)
    
    # print("done saving")
    print("Terjadi kesalahan")