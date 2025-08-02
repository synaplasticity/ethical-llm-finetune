from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling

model_name = "gpt2"

def preprocess_function(examples):
    texts = [ex["input"] + "\n" + ex["output"] for ex in examples["train"]]
    return tokenizer(texts, truncation=True, padding='max_length', max_length=512)

if __name__ == "__main__":
    dataset = load_dataset('json', data_files='hf_ethics_dataset.jsonl', split='train')

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    def preprocess_function(examples):
        texts = [ex["input"] + "\n" + ex["output"] for ex in examples["input"]]
        return tokenizer(texts, truncation=True, padding='max_length', max_length=512)

    tokenized_dataset = dataset.map(lambda examples: tokenizer(examples["input"] + "\n" + examples["output"], truncation=True, padding="max_length", max_length=512), batched=True)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir="./hf_ethics_finetuned",
        evaluation_strategy="epoch",
        learning_rate=5e-5,
        per_device_train_batch_size=4,
        num_train_epochs=3,
        weight_decay=0.01,
        save_total_limit=2,
        save_steps=500,
        logging_steps=100,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        eval_dataset=tokenized_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model("./hf_ethics_finetuned")
    tokenizer.save_pretrained("./hf_ethics_finetuned")
