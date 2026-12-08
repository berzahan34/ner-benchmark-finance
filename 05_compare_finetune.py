"""
05_compare_finetune.py
======================
Fine-tune öncesi (base) vs. sonrası modeli karşılaştırır.
İki yaklaşımla çalışır:
  A) HuggingFace'den fine-tune edilmiş modeli yükler ve değerlendirir
  B) Ollama base modeli ile HF fine-tuned modeli karşılaştırır

Çalıştırma:
    source venv/bin/activate
    python 05_compare_finetune.py
"""

import json
import logging
import re
import time
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
from tqdm import tqdm
from tabulate import tabulate
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/05_compare.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

# ── Ayarlar ──────────────────────────────────────────────────────────────────
RESULTS_DIR = Path("results")
PLOTS_DIR   = Path("results/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_PATH   = Path("data/test.jsonl")

MAX_SAMPLES = 200  # Değerlendirme için örnek sayısı
ENTITY_LABELS = {"PER", "ORG", "LOC"}

# Config oku
config_path = RESULTS_DIR / "finetune_config.json"
if config_path.exists():
    with open(config_path) as f:
        ft_config = json.load(f)
    HF_MODEL_ID         = ft_config.get("hf_model_id", "mistralai/Mistral-7B-Instruct-v0.3")
    OLLAMA_MODEL        = ft_config.get("ollama_model", "mistral:7b")
    FINETUNED_MODEL_PATH = ft_config.get("finetuned_model_path", "models/mistral_7b_finetuned")
else:
    HF_MODEL_ID          = "mistralai/Mistral-7B-Instruct-v0.3"
    OLLAMA_MODEL         = "mistral:7b"
    FINETUNED_MODEL_PATH = "models/mistral_7b_finetuned"

SYSTEM_PROMPT = """
    You are a Named Entity Recognition system for financial and business texts.

    Extract only these entity types:
    - PER: person names
    - ORG: organizations, companies, institutions
    - LOC: locations, countries, cities, regions

    Return ONLY valid JSON.
    Do not add explanation.
    Do not use markdown.

    Required format:
    {"entities":[{"text":"entity text","type":"PER"}]}

    If there are no entities, return exactly:
    {"entities":[]}
    """.strip()

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "font.size":        11,
})


# ── Veri yükleme ─────────────────────────────────────────────────────────────
def load_test_data(path: Path, max_samples=None):
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            messages = obj.get("messages", [])
            user_content = next(
                (m["content"] for m in messages if m["role"] == "user"), ""
            )
            text_match = re.search(r"Text:\s*(.+)$", user_content, re.DOTALL)
            text = text_match.group(1).strip() if text_match else user_content
            assistant_content = next(
                (m["content"] for m in messages if m["role"] == "assistant"), "{}"
            )
            try:
                gold = json.loads(assistant_content).get("entities", [])
            except Exception:
                gold = []
            samples.append({"text": text, "gold": gold})
            if max_samples and len(samples) >= max_samples:
                break
    return samples


# ── Model yükleme ─────────────────────────────────────────────────────────────
def load_base_model(model_id: str):
    """Base modeli yükle (4-bit quantize)."""
    log.info(f"Base model yükleniyor: {model_id}")
    from transformers import BitsAndBytesConfig

    bnb_config = None
    if torch.cuda.is_available():
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit           = True,
            bnb_4bit_quant_type    = "nf4",
            bnb_4bit_compute_dtype = torch.float16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config = bnb_config,
        device_map          = "auto" if torch.cuda.is_available() else "cpu",
        trust_remote_code   = True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def load_finetuned_model(base_model_id: str, adapter_path: str):
    """Fine-tune edilmiş LoRA modelini yükle."""
    log.info(f"Fine-tuned model yükleniyor: {adapter_path}")
    model, tokenizer = load_base_model(base_model_id)
    model = PeftModel.from_pretrained(model, adapter_path)
    model = model.merge_and_unload()   # LoRA ağırlıklarını birleştir
    model.eval()
    return model, tokenizer


# ── Inference ─────────────────────────────────────────────────────────────────
def run_inference(model, tokenizer, text: str, max_new_tokens: int = 256) -> str:
    """Modelden çıktı al."""
    messages = [
        {"role": "system",    "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Text:\n{text}\n\nJSON:"},
    ]

    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        prompt = f"<system>\n{SYSTEM_PROMPT}\n</system>\n<user>\nText: {text}\n</user>\n<assistant>\n"

    inputs = tokenizer(
        prompt,
        return_tensors = "pt",
        truncation     = True,
        max_length     = 768,
    )
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens = max_new_tokens,
            temperature    = 0.01,
            do_sample      = False,
            pad_token_id   = tokenizer.pad_token_id,
            eos_token_id   = tokenizer.eos_token_id,
        )

    # Yalnızca yeni token'ları decode et
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response   = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return response.strip()


def parse_response(response: str) -> list[dict]:
    """Model cevabından entity listesini çıkar."""
    try:
        return json.loads(response).get("entities", [])
    except Exception:
        pass
    for pattern in [r"```json\s*(.*?)\s*```", r'(\{[^{}]*"entities".*?\})', r'\{.*\}']:
        m = re.search(pattern, response, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1 if "entities" in pattern or "json" in pattern else 0)).get("entities", [])
            except Exception:
                pass
    return []


# ── Metrik hesaplama ──────────────────────────────────────────────────────────
def normalize_text(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.strip(".,;:!?()[]{}\"'")
    return s


def clean_entities(entities: list) -> list[dict]:
    cleaned = []

    if not isinstance(entities, list):
        return cleaned

    for e in entities:
        if not isinstance(e, dict):
            continue

        text = normalize_text(e.get("text", ""))
        typ = str(e.get("type", "")).upper().strip()

        if not text:
            continue

        if typ not in ENTITY_LABELS:
            continue

        cleaned.append({"text": text, "type": typ})

    unique = []
    seen = set()

    for e in cleaned:
        key = (e["text"], e["type"])
        if key not in seen:
            seen.add(key)
            unique.append(e)

    return unique


def entity_set(entities: list[dict]) -> set[tuple[str, str]]:
    return {
        (normalize_text(e.get("text", "")), str(e.get("type", "")).upper().strip())
        for e in entities
        if normalize_text(e.get("text", "")) and str(e.get("type", "")).upper().strip() in ENTITY_LABELS
    }


def compute_metrics(gold: list, pred: list) -> dict:
    gold = clean_entities(gold)
    pred = clean_entities(pred)

    g = entity_set(gold)
    p = entity_set(pred)

    tp = len(g & p)
    fp = len(p - g)
    fn = len(g - p)

    pr = tp / (tp + fp) if (tp + fp) else 0.0
    rc = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": pr,
        "recall": rc,
        "f1": f1,
    }


def compute_per_label(gold: list, pred: list) -> dict:
    gold = clean_entities(gold)
    pred = clean_entities(pred)

    g_all = entity_set(gold)
    p_all = entity_set(pred)

    out = {}

    for label in ENTITY_LABELS:
        g = {text for text, typ in g_all if typ == label}
        p = {text for text, typ in p_all if typ == label}

        tp = len(g & p)
        fp = len(p - g)
        fn = len(g - p)

        pr = tp / (tp + fp) if (tp + fp) else 0.0
        rc = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0

        out[label] = {
            "precision": pr,
            "recall": rc,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    return out


def evaluate_hf_model(model, tokenizer, samples: list, model_label: str) -> dict:
    """HF modeli değerlendir."""
    all_m = []; per_label_m = defaultdict(list); latencies = []

    for sample in tqdm(samples, desc=model_label):
        t0 = time.time()
        response = run_inference(model, tokenizer, sample["text"])
        latencies.append(time.time() - t0)

        pred = parse_response(response)
        all_m.append(compute_metrics(sample["gold"], pred))
        for lbl, m in compute_per_label(sample["gold"], pred).items():
            per_label_m[lbl].append(m)

    n = len(all_m)
    total_tp = sum(m["tp"] for m in all_m)
    total_fp = sum(m["fp"] for m in all_m)
    total_fn = sum(m["fn"] for m in all_m)
    pr = total_tp/(total_tp+total_fp) if (total_tp+total_fp) else 0.0
    rc = total_tp/(total_tp+total_fn) if (total_tp+total_fn) else 0.0
    f1 = 2*pr*rc/(pr+rc) if (pr+rc) else 0.0

    label_summary = {
        lbl: {
            "precision": sum(m["precision"] for m in ms)/len(ms),
            "recall":    sum(m["recall"]    for m in ms)/len(ms),
            "f1":        sum(m["f1"]        for m in ms)/len(ms),
        }
        for lbl, ms in per_label_m.items()
    }

    return {
        "model":            model_label,
        "n_samples":        n,
        "micro":            {"precision": pr, "recall": rc, "f1": f1},
        "macro":            {
            "f1":        sum(m["f1"]        for m in all_m)/n,
            "precision": sum(m["precision"] for m in all_m)/n,
            "recall":    sum(m["recall"]    for m in all_m)/n,
        },
        "per_label":        label_summary,
        "avg_latency_sec":  sum(latencies)/len(latencies),
    }


# ── Görselleştirme ────────────────────────────────────────────────────────────
def plot_before_after(base_result: dict, ft_result: dict):
    """Fine-tune öncesi/sonrası karşılaştırma grafikleri."""
    base_color = "#7C3AED"
    ft_color   = "#10B981"

    # --- Grafik 1: Genel Metrikler Bar ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    metrics = ["Micro F1", "Precision", "Recall", "Macro F1"]
    base_vals = [
        base_result["micro"]["f1"],
        base_result["micro"]["precision"],
        base_result["micro"]["recall"],
        base_result["macro"]["f1"],
    ]
    ft_vals = [
        ft_result["micro"]["f1"],
        ft_result["micro"]["precision"],
        ft_result["micro"]["recall"],
        ft_result["macro"]["f1"],
    ]

    x = np.arange(len(metrics))
    w = 0.35

    ax = axes[0]
    bars1 = ax.bar(x - w/2, base_vals, w, label="Base Model",   color=base_color, alpha=0.85)
    bars2 = ax.bar(x + w/2, ft_vals,   w, label="Fine-Tuned",   color=ft_color,   alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(f"Base vs Fine-Tuned: Genel Metrikler\n({OLLAMA_MODEL})", fontweight="bold")
    ax.legend()

    for bar in bars1 + bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.01,
                f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    # --- Grafik 2: Label Bazlı F1 ---
    labels = ["PER", "ORG", "LOC"]
    base_lbl = [base_result["per_label"].get(l, {}).get("f1", 0) for l in labels]
    ft_lbl   = [ft_result["per_label"].get(l, {}).get("f1", 0)   for l in labels]

    x2 = np.arange(len(labels))
    ax2 = axes[1]
    ax2.bar(x2 - w/2, base_lbl, w, label="Base",      color=base_color, alpha=0.85)
    ax2.bar(x2 + w/2, ft_lbl,   w, label="Fine-Tuned",color=ft_color,   alpha=0.85)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=13)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("F1 Score")
    ax2.set_title("Base vs Fine-Tuned: Entity Türü F1", fontweight="bold")
    ax2.legend()

    plt.tight_layout()
    path = PLOTS_DIR / "06_finetune_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Grafik kaydedildi: {path}")

    # --- Grafik 3: İyileşme Yüzdesi ---
    fig, ax = plt.subplots(figsize=(10, 5))
    all_metrics = ["Micro F1", "Precision", "Recall", "PER F1", "ORG F1", "LOC F1"]
    improvements = [
        (ft_result["micro"]["f1"]        - base_result["micro"]["f1"])        * 100,
        (ft_result["micro"]["precision"]  - base_result["micro"]["precision"]) * 100,
        (ft_result["micro"]["recall"]     - base_result["micro"]["recall"])    * 100,
        (ft_result["per_label"].get("PER",{}).get("f1",0) - base_result["per_label"].get("PER",{}).get("f1",0)) * 100,
        (ft_result["per_label"].get("ORG",{}).get("f1",0) - base_result["per_label"].get("ORG",{}).get("f1",0)) * 100,
        (ft_result["per_label"].get("LOC",{}).get("f1",0) - base_result["per_label"].get("LOC",{}).get("f1",0)) * 100,
    ]
    colors = [ft_color if v >= 0 else "#EF4444" for v in improvements]
    bars = ax.bar(all_metrics, improvements, color=colors, alpha=0.85, edgecolor="white")
    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.set_ylabel("İyileşme (Yüzde Puan)")
    ax.set_title("Fine-Tune İyileşme Miktarı (Base → Fine-Tuned)", fontweight="bold")
    ax.set_xticklabels(all_metrics, rotation=15, ha="right")
    for bar, val in zip(bars, improvements):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + (0.3 if val >= 0 else -0.8),
                f"{val:+.2f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    path = PLOTS_DIR / "07_improvement.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Grafik kaydedildi: {path}")


def print_comparison_table(base_result: dict, ft_result: dict):
    """Karşılaştırma tablosu yazdır."""
    rows = []
    for label, res in [("Base Model", base_result), ("Fine-Tuned", ft_result)]:
        rows.append({
            "Model":     label,
            "Micro F1":  f"{res['micro']['f1']:.4f}",
            "Precision": f"{res['micro']['precision']:.4f}",
            "Recall":    f"{res['micro']['recall']:.4f}",
            "Macro F1":  f"{res['macro']['f1']:.4f}",
            "PER F1":    f"{res['per_label'].get('PER',{}).get('f1',0):.4f}",
            "ORG F1":    f"{res['per_label'].get('ORG',{}).get('f1',0):.4f}",
            "LOC F1":    f"{res['per_label'].get('LOC',{}).get('f1',0):.4f}",
            "Latency":   f"{res['avg_latency_sec']:.2f}s",
        })

    # Delta satırı
    rows.append({
        "Model":     "Δ İyileşme",
        "Micro F1":  f"{(ft_result['micro']['f1']-base_result['micro']['f1'])*100:+.2f}%",
        "Precision": f"{(ft_result['micro']['precision']-base_result['micro']['precision'])*100:+.2f}%",
        "Recall":    f"{(ft_result['micro']['recall']-base_result['micro']['recall'])*100:+.2f}%",
        "Macro F1":  f"{(ft_result['macro']['f1']-base_result['macro']['f1'])*100:+.2f}%",
        "PER F1":    f"{(ft_result['per_label'].get('PER',{}).get('f1',0)-base_result['per_label'].get('PER',{}).get('f1',0))*100:+.2f}%",
        "ORG F1":    f"{(ft_result['per_label'].get('ORG',{}).get('f1',0)-base_result['per_label'].get('ORG',{}).get('f1',0))*100:+.2f}%",
        "LOC F1":    f"{(ft_result['per_label'].get('LOC',{}).get('f1',0)-base_result['per_label'].get('LOC',{}).get('f1',0))*100:+.2f}%",
        "Latency":   "-",
    })

    df = pd.DataFrame(rows)
    print("\n" + "="*80)
    print(f"FINE-TUNE ETKİSİ: {OLLAMA_MODEL}")
    print("="*80)
    print(tabulate(df, headers="keys", tablefmt="fancy_grid", showindex=False))

    csv_path = RESULTS_DIR / "finetune_comparison.csv"
    df.to_csv(csv_path, index=False)
    log.info(f"Tablo kaydedildi: {csv_path}")


# ── Önceki base model sonucunu yükle (Ollama değerlendirmesinden) ─────────────
def load_base_results_from_ollama() -> dict:
    """01_evaluate_models.py'den base model sonuçlarını yükle."""
    safe = OLLAMA_MODEL.replace(":", "_").replace("/", "_")
    path = RESULTS_DIR / f"{safe}_results.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    Path("logs").mkdir(exist_ok=True)

    log.info("="*60)
    log.info("Fine-Tune Karşılaştırması Başlıyor")
    log.info("="*60)
    log.info(f"Model: {OLLAMA_MODEL} → {HF_MODEL_ID}")

    # Test verisi yükle
    samples = load_test_data(DATA_PATH, max_samples=MAX_SAMPLES)
    log.info(f"Test örnekleri: {len(samples)}")

    # ── Base model sonuçlarını al ──────────────────────────────────────────
    base_ollama = load_base_results_from_ollama()

    if base_ollama:
        log.info("Base model sonuçları Ollama değerlendirmesinden yüklendi.")
        base_result = base_ollama
    else:
        # HF'den base modeli yükle ve değerlendir
        log.info("Base model HuggingFace'den yükleniyor ve değerlendiriliyor...")
        base_model, base_tok = load_base_model(HF_MODEL_ID)
        base_result = evaluate_hf_model(base_model, base_tok, samples, "Base Model")
        # Belleği boşalt
        del base_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        with open(RESULTS_DIR / "base_hf_results.json", "w") as f:
            json.dump(base_result, f, indent=2)

    # ── Fine-tuned modeli yükle ve değerlendir ─────────────────────────────
    ft_path = Path(FINETUNED_MODEL_PATH)
    if not ft_path.exists():
        log.error(f"Fine-tuned model bulunamadı: {ft_path}")
        log.error("Önce 04_finetune.py çalıştırın.")
        exit(1)

    log.info(f"Fine-tuned model değerlendiriliyor: {ft_path}")
    ft_model, ft_tok = load_finetuned_model(HF_MODEL_ID, str(ft_path))
    ft_result = evaluate_hf_model(ft_model, ft_tok, samples, "Fine-Tuned")

    with open(RESULTS_DIR / "finetuned_results.json", "w") as f:
        json.dump(ft_result, f, indent=2)

    # ── Karşılaştırma ──────────────────────────────────────────────────────
    print_comparison_table(base_result, ft_result)
    plot_before_after(base_result, ft_result)

    # Final özet
    improvement = (ft_result["micro"]["f1"] - base_result["micro"]["f1"]) * 100
    log.info("\n" + "="*50)
    log.info("SONUÇ")
    log.info("="*50)
    log.info(f"Base F1:       {base_result['micro']['f1']:.4f}")
    log.info(f"Fine-Tuned F1: {ft_result['micro']['f1']:.4f}")
    log.info(f"İyileşme:      {improvement:+.2f} puan")

    if improvement > 0:
        log.info(f"✅ Fine-tune {improvement:.2f} puanlık F1 artışı sağladı!")
    else:
        log.info(f"⚠️  Fine-tune beklenen iyileşmeyi sağlamadı ({improvement:.2f} pp).")
        log.info("   Epoch sayısını, learning rate'i veya veri kalitesini kontrol edin.")

    log.info(f"\nGrafikler: {PLOTS_DIR}/")
    log.info("Tüm adımlar tamamlandı! 🎉")
