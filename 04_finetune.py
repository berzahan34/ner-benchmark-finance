"""
04_finetune.py
==============
En iyi modeli QLoRA ile fine-tune eder.

Gereksinimler:
  - GPU (8GB+ VRAM önerilir, 4GB minimum)
  - HuggingFace hesabı (bazı modeller için token gerekli)

Çalıştırma:
    source venv/bin/activate
    huggingface-cli login    # (gerekiyorsa)
    python 04_finetune.py

Notlar:
  - CUDA yoksa CPU'da çalışır ama ÇOK yavaş olur
  - Google Colab Pro veya Kaggle (T4 GPU) alternatif olarak kullanılabilir
"""

import json
import logging
import os
from pathlib import Path

import torch
from datasets import load_from_disk, Dataset
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
)

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/04_finetune.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

# ── Ayarlar ──────────────────────────────────────────────────────────────────
RESULTS_DIR   = Path("results")
FT_DATA_DIR   = Path("data/finetune")
MODELS_DIR    = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

# Config oku
config_path = RESULTS_DIR / "finetune_config.json"
if config_path.exists():
    with open(config_path) as f:
        ft_config = json.load(f)
    HF_MODEL_ID    = ft_config["hf_model_id"]
    OLLAMA_MODEL   = ft_config["ollama_model"]
else:
    # Varsayılan
    HF_MODEL_ID    = "mistralai/Mistral-7B-Instruct-v0.3"
    OLLAMA_MODEL   = "mistral:7b"

# Çıktı klasörü
safe_name      = OLLAMA_MODEL.replace(":", "_").replace("/", "_")
OUTPUT_DIR     = MODELS_DIR / f"{safe_name}_finetuned"
OUTPUT_DIR.mkdir(exist_ok=True)

# ── QLoRA Konfigürasyonu ──────────────────────────────────────────────────────
QLORA_CONFIG = LoraConfig(
    task_type    = TaskType.CAUSAL_LM,
    r            = 16,           # LoRA rank (daha yüksek = daha fazla parametre)
    lora_alpha   = 32,           # Scaling faktörü (genellikle 2*r)
    lora_dropout = 0.05,
    bias         = "none",
    target_modules = [           # Modele göre değişebilir
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
)

# ── Eğitim Parametreleri ──────────────────────────────────────────────────────
TRAINING_ARGS = TrainingArguments(
    output_dir                  = str(OUTPUT_DIR),
    num_train_epochs            = 3,
    per_device_train_batch_size = 2,       # GPU belleğine göre ayarla
    per_device_eval_batch_size  = 2,
    gradient_accumulation_steps = 8,       # Efektif batch = 2*8 = 16
    learning_rate               = 2e-4,
    warmup_ratio                = 0.05,
    lr_scheduler_type           = "cosine",
    fp16                        = torch.cuda.is_available(),   # GPU varsa fp16
    bf16                        = False,
    logging_steps               = 20,
    eval_strategy               = "steps",
    eval_steps                  = 100,
    save_strategy               = "steps",
    save_steps                  = 100,
    load_best_model_at_end      = True,
    metric_for_best_model       = "eval_loss",
    greater_is_better           = False,
    save_total_limit            = 3,
    report_to                   = "none",   # "wandb" ekleyebilirsiniz
    dataloader_num_workers      = 0,
    remove_unused_columns       = False,
    ddp_find_unused_parameters  = False,
)

# ── Yardımcı Fonksiyonlar ─────────────────────────────────────────────────────
def load_model_and_tokenizer(model_id: str):
    """Modeli 4-bit quantize ile yükle."""
    log.info(f"Model yukleniyor: {model_id}")

    # BitsAndBytes 4-bit config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit              = True,
        bnb_4bit_quant_type       = "nf4",
        bnb_4bit_compute_dtype    = torch.float16,
        bnb_4bit_use_double_quant = True,
    )

    device_map = "auto" if torch.cuda.is_available() else "cpu"

    # CUDA yoksa 4-bit kapatılır
    if not torch.cuda.is_available():
        log.warning("CUDA bulunamadi! CPU'da egitim cok yavas olacak.")
        log.warning("Google Colab veya Kaggle kullanmayi dusunun.")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype   = torch.float32,
            device_map    = device_map,
            trust_remote_code = True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config   = bnb_config,
            device_map            = device_map,
            trust_remote_code     = True,
        )

    model.config.use_cache = False
    model.config.pretraining_tp = 1

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token    = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    log.info("Model ve tokenizer yuklendi.")
    return model, tokenizer


def apply_qlora(model):
    """QLoRA'yı modele uygula."""
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, QLORA_CONFIG)
    model.print_trainable_parameters()
    return model


def format_sample(sample: dict, tokenizer) -> dict:
    """
    Örneği tokenize et.
    Chat formatı: [SYSTEM] ... [USER] ... [ASSISTANT] ...
    """
    messages_str = sample.get("text", "")
    try:
        messages = json.loads(messages_str)
    except json.JSONDecodeError:
        return {"input_ids": [], "attention_mask": [], "labels": []}

    # apply_chat_template kullan (model destekliyorsa)
    try:
        full_text = tokenizer.apply_chat_template(
            messages,
            tokenize      = False,
            add_generation_prompt = False,
        )
    except Exception:
        # Fallback: basit birleştirme
        parts = []
        for msg in messages:
            role    = msg.get("role", "")
            content = msg.get("content", "")
            parts.append(f"<{role}>\n{content}\n</{role}>")
        full_text = "\n".join(parts) + tokenizer.eos_token

    # Tokenize
    MAX_LENGTH = 512
    tokenized = tokenizer(
        full_text,
        truncation  = True,
        max_length  = MAX_LENGTH,
        padding     = False,
        return_tensors = None,
    )

    # Labels: yalnızca assistant kısmını eğit (diğerleri -100)
    input_ids = tokenized["input_ids"]
    labels    = [-100] * len(input_ids)

    # Basit yaklaşım: tüm token'lar eğitilir
    # Gelişmiş yaklaşım için assistant cevabının başlangıcını bul
    labels = input_ids.copy()

    return {
        "input_ids":      input_ids,
        "attention_mask": tokenized["attention_mask"],
        "labels":         labels,
    }


def load_and_prepare_dataset(tokenizer):
    """Dataset yükle ve tokenize et."""
    dataset_path = FT_DATA_DIR / "ner_dataset"

    if dataset_path.exists():
        log.info(f"Dataset yukleniyor: {dataset_path}")
        dataset = load_from_disk(str(dataset_path))
    else:
        # Fallback: JSONL dosyalarından yükle
        log.warning("Kayitli dataset bulunamadi, JSONL'den yukleniyor...")
        train_path = FT_DATA_DIR / "train_formatted.jsonl"
        valid_path = FT_DATA_DIR / "valid_formatted.jsonl"

        def load_jsonl_to_dataset(path):
            samples = []
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        samples.append({
                            "text": json.dumps(obj["messages"], ensure_ascii=False)
                        })
            return Dataset.from_list(samples)

        from datasets import DatasetDict
        dataset = DatasetDict({
            "train":      load_jsonl_to_dataset(train_path),
            "validation": load_jsonl_to_dataset(valid_path),
        })

    log.info(f"Train: {len(dataset['train'])} | Valid: {len(dataset['validation'])}")

    # Tokenize
    log.info("Tokenize ediliyor...")
    tokenize_fn = lambda sample: format_sample(sample, tokenizer)

    tokenized = dataset.map(
        tokenize_fn,
        remove_columns = dataset["train"].column_names,
        batched        = False,
        desc           = "Tokenizing",
    )

    # Boş örnekleri filtrele
    tokenized = tokenized.filter(lambda x: len(x["input_ids"]) > 0)
    log.info(f"Tokenize sonrasi - Train: {len(tokenized['train'])} | Valid: {len(tokenized['validation'])}")

    return tokenized


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    Path("logs").mkdir(exist_ok=True)

    log.info("="*60)
    log.info(f"Fine-Tune Basliyor: {HF_MODEL_ID}")
    log.info("="*60)

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
        log.info(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        log.warning("GPU bulunamadi, CPU kullanilacak.")

    # 1. Model yükle
    model, tokenizer = load_model_and_tokenizer(HF_MODEL_ID)

    # 2. QLoRA uygula
    model = apply_qlora(model)

    # 3. Dataset hazırla
    tokenized_dataset = load_and_prepare_dataset(tokenizer)

    # 4. Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer        = tokenizer,
        model            = model,
        label_pad_token_id = -100,
        pad_to_multiple_of = 8,
    )

    # 5. Trainer
    trainer = Trainer(
        model           = model,
        args            = TRAINING_ARGS,
        train_dataset   = tokenized_dataset["train"],
        eval_dataset    = tokenized_dataset["validation"],
        data_collator   = data_collator,
        callbacks       = [EarlyStoppingCallback(early_stopping_patience=3)],
    )

    # 6. Eğit
    log.info("Egitim basliyor...")
    train_result = trainer.train()

    # 7. Kaydet
    log.info("Model kaydediliyor...")
    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    # Eğitim metrikleri kaydet
    metrics = train_result.metrics
    metrics_path = OUTPUT_DIR / "train_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    log.info(f"\nEgitim tamamlandi!")
    log.info(f"Model kaydedildi: {OUTPUT_DIR}")
    log.info(f"Egitim suresi:    {metrics.get('train_runtime', 0):.1f}s")
    log.info(f"Final train loss: {metrics.get('train_loss', 0):.4f}")
    log.info(f"\nSonraki adim: python 05_compare_finetune.py")

    # LoRA adapter path'i kaydet
    config = {}
    if (RESULTS_DIR / "finetune_config.json").exists():
        with open(RESULTS_DIR / "finetune_config.json") as f:
            config = json.load(f)
    config["finetuned_model_path"] = str(OUTPUT_DIR)
    with open(RESULTS_DIR / "finetune_config.json", "w") as f:
        json.dump(config, f, indent=2)
