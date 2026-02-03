import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType
from transformers import DataCollatorForSeq2Seq
model_name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

bnb_config = BitsAndBytesConfig(
    load_in_8bit=True
)

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto"
)

#Data  80k Code Debugging and Explanation
dataset = load_dataset("nickrosh/Evol-Instruct-Code-80k-v1")


SYSTEM_PROMPT = (
    "You are a university programming lab assistant.\n"
    "Your job is to help students debug code and understand mistakes.\n"
    "Always explain step by step before giving the final solution.\n"
    "Focus on why the code is wrong, how to fix it, and time complexity.\n\n"
)

def format_prompt(instruction, inp):
    return (  SYSTEM_PROMPT
        +f"Instruction:\n{instruction}\n\n"
        +f"Student Input:\n{inp}\n\n"
        +"Answer:\n")

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True,
    label_pad_token_id=-100,   
    return_tensors="pt",
)


# TOKENIZATION
def tokenize_function(examples):
    input_ids = []
    labels = []

    instructions = examples["instruction"]
    outputs = examples["output"]


    inputs = examples["input"] if "input" in examples else [""] * len(instructions)

    for inst, inp, out in zip(instructions, inputs, outputs):
        prompt = format_prompt(inst, inp)
        full_text = prompt + out

        tokenized_full = tokenizer(
            full_text,
            truncation=True,
            max_length=768
        )

        tokenized_prompt = tokenizer(
            prompt,
            truncation=True,
            max_length=512
        )

        prompt_len = len(tokenized_prompt["input_ids"])
        label = [-100] * prompt_len + tokenized_full["input_ids"][prompt_len:]

        input_ids.append(tokenized_full["input_ids"])
        labels.append(label)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": [[1] * len(ids) for ids in input_ids],
    }


tokenized_datasets = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=dataset["train"].column_names,
)
base_dataset = tokenized_datasets["train"]
#data set does not have a valiton we make it manually
split_dataset = base_dataset.train_test_split(
    test_size=0.05,   # %5 validation (≈4k sample)
    seed=42
)

train_dataset = split_dataset["train"]
eval_dataset = split_dataset["test"]

# LORA CONFIG

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    inference_mode=False,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()


# TRAINING ARGS

training_args = TrainingArguments(
    output_dir="./deepseek-lab-assistant",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    dataloader_pin_memory=True,
    dataloader_num_workers=0,
    dataloader_persistent_workers=False,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=50,
    save_steps=500,
    save_total_limit=2,
    eval_strategy="steps",
    eval_steps=500,
    report_to="none",
    remove_unused_columns=False,
)


# TRAINER

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
)


# INFERENCE FUNCTION

def generate_response(user_question):
    prompt = (
        SYSTEM_PROMPT
        + f"Instruction:\n{user_question}\n\n"
        + "Student Input:\n\n"
        + "Answer:\n"
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=True,
            top_p=0.9,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id
        )

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return decoded[len(prompt):].strip()

if __name__ == "__main__":
    import torch.multiprocessing as mp
    mp.freeze_support()

    trainer.train()
    #SAVE  LoRA MODEL  AND TOKENIZER
    model.save_pretrained("./deepseek-lab-assistant-lora")
    tokenizer.save_pretrained("./deepseek-lab-assistant-lora")