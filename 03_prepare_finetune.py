"""
03_prepare_finetune.py
======================
Fine-tune için veriyi hazırlar:
  - train.jsonl ve valid.jsonl'yi HuggingFace formatına dönüştürür
  - En iyi modelin HuggingFace karşılığını belirler
  - Tokenizer uyumluluğunu kontrol eder

Çalıştırma:
    source venv/bin/activate
    python 03_prepare_finetune.py
"""

import json
import logging
from pathlib import Path
from datasets import Dataset, DatasetDict

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/03_prepare.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

# ── Ayarlar ──────────────────────────────────────────────────────────────────
DATA_DIR    = Path("data")
RESULTS_DIR = Path("results")
FT_DATA_DIR = Path("data/finetune")
FT_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Ollama model → HuggingFace model ID eşlemesi
# NOT: Bu eşlemeleri kendi tercihinize göre güncelleyin.
# Fine-tune için 4-bit quantize edilmiş versiyonları kullanacağız.
MODEL_MAPPING = {
    "gemma3:4b":        "google/gemma-3-4b-it",
    "llama3.1:8b":      "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "mistral:7b":       "mistralai/Mistral-7B-Instruct-v0.3",
    "phi3:3.8b":        "microsoft/Phi-3-mini-4k-instruct",
    "nemotron-mini:4b": "nvidia/Minitron-4B-Base",
}

# ── Sistem prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a Named Entity Recognition system for financial and business texts.\n"
    "Extract only these entity types:\n"
    "- PER: person names\n"
    "- ORG: organizations, companies, institutions\n"
    "- LOC: locations, countries, cities, regions\n\n"
    "Return ONLY valid JSON. Do not add explanation. Do not use markdown.\n"
    "Required format:\n"
    "{\"entities\":[{\"text\":\"entity text\",\"type\":\"PER\"}]}\n\n"
    "If there are no entities, return exactly:\n"
    "{\"entities\":[]}"
)


def build_chat_format(user_text: str, assistant_response: str, model_id: str) -> str:
    """
    Modele göre uygun chat formatını oluştur.
    HuggingFace tokenizer.apply_chat_template() bunu otomatik yapacak,
    burada ham string formatını döndürüyoruz.
    """
    return {
        "system":    SYSTEM_PROMPT,
        "user":      user_text,
        "assistant": assistant_response,
    }


def load_jsonl(path: Path) -> list[dict]:
    """JSONL dosyasını yükle."""
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples

def normalize_assistant_json(assistant_content: str) -> str:
    """
    Fine-tune cevabını sadeleştirir.
    start/end alanlarını kaldırır çünkü inference ve metrikte kullanmıyoruz.
    """
    try:
        obj = json.loads(assistant_content)
        entities = obj.get("entities", [])

        cleaned = []
        for e in entities:
            text = str(e.get("text", "")).strip()
            typ = str(e.get("type", "")).upper().strip()

            if not text:
                continue

            if typ not in {"PER", "ORG", "LOC"}:
                continue

            cleaned.append(
                {
                    "text": text,
                    "type": typ,
                }
            )

        return json.dumps({"entities": cleaned}, ensure_ascii=False)

    except Exception:
        return json.dumps({"entities": []}, ensure_ascii=False)


def jsonl_to_hf_format(samples: list[dict]) -> list[dict]:
    """
    Mevcut JSONL formatını HuggingFace fine-tune formatına dönüştürür.

    Önemli:
      - assistant cevabındaki start/end kaldırılır
      - base evaluation promptu ile fine-tune promptu aynı hale getirilir
    """
    converted = []

    for sample in samples:
        messages = sample.get("messages", [])

        user_msg = next((m for m in messages if m["role"] == "user"), None)
        asst_msg = next((m for m in messages if m["role"] == "assistant"), None)

        if not user_msg or not asst_msg:
            continue

        assistant_clean = normalize_assistant_json(asst_msg["content"])

        new_messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_msg["content"],
            },
            {
                "role": "assistant",
                "content": assistant_clean,
            },
        ]

        converted.append({"messages": new_messages})

    return converted



def validate_sample(sample: dict) -> bool:
    """Örneğin geçerli olup olmadığını kontrol et."""
    try:
        messages = sample.get("messages", [])
        asst = next(m for m in messages if m["role"] == "assistant")
        entities = json.loads(asst["content"])
        return "entities" in entities
    except Exception:
        return False


def get_best_model() -> str:
    """En iyi modeli results/best_model.txt'den oku."""
    path = RESULTS_DIR / "best_model.txt"
    if path.exists():
        with open(path) as f:
            model = f.read().strip()
        log.info(f"En iyi model: {model}")
        return model
    else:
        log.warning("best_model.txt bulunamadı, varsayılan: mistral:7b")
        return "mistral:7b"


def get_hf_model_id(ollama_model: str) -> str:
    """Ollama model adından HuggingFace model ID'sini döndür."""
    hf_id = MODEL_MAPPING.get(ollama_model)
    if not hf_id:
        log.warning(f"HuggingFace eşlemesi bulunamadı: {ollama_model}")
        log.warning("MODEL_MAPPING'i güncelleyin veya manuel girin.")
        # Kullanıcıdan manuel giriş
        hf_id = input(f"HuggingFace model ID girin ({ollama_model} için): ").strip()
    return hf_id


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    Path("logs").mkdir(exist_ok=True)

    # En iyi modeli al
    best_ollama_model = get_best_model()
    hf_model_id       = get_hf_model_id(best_ollama_model)

    log.info(f"Fine-tune edilecek model: {hf_model_id}")

    # Config kaydet
    config = {
        "ollama_model":  best_ollama_model,
        "hf_model_id":   hf_model_id,
    }
    config_path = RESULTS_DIR / "finetune_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    log.info(f"Config kaydedildi: {config_path}")

    # Verileri yükle
    log.info("Veriler yükleniyor...")
    train_raw = load_jsonl(DATA_DIR / "train.jsonl")
    valid_raw = load_jsonl(DATA_DIR / "valid.jsonl")
    test_raw  = load_jsonl(DATA_DIR / "test.jsonl")

    log.info(f"Train: {len(train_raw)} örnek")
    log.info(f"Valid: {len(valid_raw)} örnek")
    log.info(f"Test:  {len(test_raw)} örnek")

    # Dönüştür
    log.info("HuggingFace formatına dönüştürülüyor...")
    train_hf = jsonl_to_hf_format(train_raw)
    valid_hf = jsonl_to_hf_format(valid_raw)
    test_hf  = jsonl_to_hf_format(test_raw)

    # Doğrula
    train_valid = [s for s in train_hf if validate_sample(s)]
    valid_valid = [s for s in valid_hf  if validate_sample(s)]
    log.info(f"Geçerli train: {len(train_valid)}/{len(train_hf)}")
    log.info(f"Geçerli valid: {len(valid_valid)}/{len(valid_hf)}")

    # HuggingFace Dataset oluştur
    def to_hf_dataset(samples):
        # messages listesini stringe çevir (HF Dataset için)
        return Dataset.from_list([
            {"text": json.dumps(s["messages"], ensure_ascii=False)}
            for s in samples
        ])

    dataset = DatasetDict({
        "train":      to_hf_dataset(train_valid),
        "validation": to_hf_dataset(valid_valid),
        "test":       to_hf_dataset(test_hf),
    })

    # Kaydet
    dataset_path = FT_DATA_DIR / "ner_dataset"
    dataset.save_to_disk(str(dataset_path))
    log.info(f"Dataset kaydedildi: {dataset_path}")

    # JSONL olarak da kaydet (yedek)
    for split_name, split_data in [("train", train_valid), ("valid", valid_valid)]:
        out_path = FT_DATA_DIR / f"{split_name}_formatted.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for sample in split_data:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        log.info(f"JSONL kaydedildi: {out_path}")

    # Örnek göster
    log.info("\nÖrnek eğitim verisi:")
    sample = train_valid[0]
    for msg in sample["messages"]:
        log.info(f"  [{msg['role']}]: {msg['content'][:100]}...")

    log.info(f"\nVeri hazırlama tamamlandı!")
    log.info(f"HuggingFace model: {hf_model_id}")
    log.info(f"Sonraki adım:      python 04_finetune.py")

    # Bellek tahmini
    log.info("\n--- GPU Bellek Tahmini ---")
    log.info("4-bit QLoRA fine-tune için:")
    log.info("  ~3.8B param model → ~4-5 GB VRAM")
    log.info("  ~7-8B param model → ~6-8 GB VRAM")
    log.info("  Minimum önerilen: 8 GB VRAM (RTX 3070/4060 vb.)")
