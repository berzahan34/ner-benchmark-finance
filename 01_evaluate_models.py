"""
01_evaluate_models.py
=====================
5 Ollama modelini test.jsonl üzerinde değerlendirir.

DÜZELTİLMİŞ SÜRÜM:
  - start/end istemez çünkü metrikte kullanılmıyor
  - Ollama JSON mode kullanır: format="json"
  - parse hatasını doğru sayar
  - label bazlı metrikleri corpus-level hesaplar
  - results/ klasör yapısını bozmaz

Çalıştırma:
    venv\\Scripts\\activate        # Windows
    python 01_evaluate_models.py
"""

import json
import re
import time
import logging
import subprocess
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm


# ── Logging ───────────────────────────────────────────────────────────────────
Path("logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/01_evaluate.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)


# ── CUDA / GPU Tespiti ────────────────────────────────────────────────────────
def detect_gpu() -> dict:
    info = {"cuda": False, "cuda_version": None, "gpu_name": None}

    try:
        import torch

        if torch.cuda.is_available():
            info["cuda"] = True
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda
            return info
    except Exception:
        pass

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            info["cuda"] = True
            info["gpu_name"] = result.stdout.strip().split("\n")[0]
            return info
    except Exception:
        pass

    return info


gpu_info = detect_gpu()


# ── Ayarlar ───────────────────────────────────────────────────────────────────
if gpu_info["cuda"]:
    MAX_SAMPLES = None
    WORKERS = 4          # 4 bazen Ollama cevabını bozabiliyor; önce 2 daha güvenli
    TIMEOUT = 120
    log.info(f"GPU tespit edildi: {gpu_info.get('gpu_name', 'Bilinmiyor')}")
    log.info(f"Mod: TÜM TEST SETİ, {WORKERS} paralel istek")
else:
    MAX_SAMPLES = 200
    WORKERS = 1
    TIMEOUT = 180
    log.warning("GPU bulunamadı, CPU modu aktif")
    log.warning(f"Mod: {MAX_SAMPLES} örnek, {WORKERS} paralel istek")


OLLAMA_URL = "http://localhost:11434/api/generate"
DATA_PATH = Path("data/test.jsonl")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

MODELS = [
    "gemma3:4b",
    "llama3.1:8b",
    "mistral:7b",
    "phi3:3.8b",
    "nemotron-mini:4b",
]

ENTITY_LABELS = ["PER", "ORG", "LOC"]


# ── Prompt ────────────────────────────────────────────────────────────────────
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


def make_prompt(text: str) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Text:\n{text}\n\n"
        f"JSON:"
    )


# ── Veri Yükleme ──────────────────────────────────────────────────────────────
def load_test_data(path: Path, max_samples=None) -> list[dict]:
    samples = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            obj = json.loads(line)
            messages = obj.get("messages", [])

            user_content = next(
                (m.get("content", "") for m in messages if m.get("role") == "user"),
                "",
            )
            assistant_content = next(
                (m.get("content", "") for m in messages if m.get("role") == "assistant"),
                "{}",
            )

            text_match = re.search(r"Text:\s*(.+)$", user_content, re.DOTALL)
            text = text_match.group(1).strip() if text_match else user_content.strip()

            try:
                gold = json.loads(assistant_content).get("entities", [])
            except Exception:
                gold = []

            samples.append(
                {
                    "text": text,
                    "gold": clean_entities(gold),
                }
            )

            if max_samples and len(samples) >= max_samples:
                break

    return samples


# ── Entity Temizleme ──────────────────────────────────────────────────────────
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

    # Duplicate entityleri temizle
    unique = []
    seen = set()
    for e in cleaned:
        key = (e["text"], e["type"])
        if key not in seen:
            seen.add(key)
            unique.append(e)

    return unique


# ── Ollama İsteği ─────────────────────────────────────────────────────────────
def query_ollama(model: str, text: str) -> tuple[str, float, bool]:
    """
    Return:
        response_text, latency_sec, request_ok
    """
    payload = {
        "model": model,
        "prompt": make_prompt(text),
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0,
            "top_p": 1,
            "num_predict": 220,
            "num_ctx": 2048,
            "num_gpu": 99 if gpu_info["cuda"] else 0,
        },
    }

    t0 = time.time()

    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=TIMEOUT)
        r.raise_for_status()
        response = r.json().get("response", "").strip()
        return response, time.time() - t0, True
    except requests.exceptions.Timeout:
        return "", TIMEOUT, False
    except Exception as e:
        log.debug(f"Ollama hata: {e}")
        return "", time.time() - t0, False


# ── JSON Parse ────────────────────────────────────────────────────────────────
def parse_entities(response: str) -> tuple[list[dict], bool]:
    """
    Return:
        entities, parse_ok

    parse_ok=True demek:
      - JSON okunabildi
      - içinde entities alanı vardı

    {"entities": []} parse hatası değildir.
    """

    if not response or not response.strip():
        return [], False

    candidates = []

    # 1) direkt response
    candidates.append(response.strip())

    # 2) ```json ... ``` bloğu varsa
    for pat in [r"```json\s*(.*?)\s*```", r"```\s*(.*?)\s*```"]:
        m = re.search(pat, response, re.DOTALL)
        if m:
            candidates.append(m.group(1).strip())

    # 3) response içinde ilk JSON objesini yakala
    m = re.search(r"\{.*\}", response, re.DOTALL)
    if m:
        candidates.append(m.group(0).strip())

    for candidate in candidates:
        try:
            obj = json.loads(candidate)

            if isinstance(obj, dict) and "entities" in obj:
                return clean_entities(obj.get("entities", [])), True

            if isinstance(obj, list):
                return clean_entities(obj), True

        except Exception:
            continue

    return [], False


# ── Metrikler ─────────────────────────────────────────────────────────────────
def entity_set(entities: list[dict]) -> set[tuple[str, str]]:
    return {
        (normalize_text(e.get("text", "")), str(e.get("type", "")).upper().strip())
        for e in entities
        if normalize_text(e.get("text", "")) and str(e.get("type", "")).upper().strip() in ENTITY_LABELS
    }


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def compute_corpus_metrics(golds: list[list[dict]], preds: list[list[dict]]) -> dict:
    total_tp = 0
    total_fp = 0
    total_fn = 0

    label_counts = {
        label: {"tp": 0, "fp": 0, "fn": 0}
        for label in ENTITY_LABELS
    }

    example_f1s = []
    non_empty_example_f1s = []

    exact_match = 0
    empty_gold_count = 0
    empty_gold_correct = 0

    for gold, pred in zip(golds, preds):
        g = entity_set(gold)
        p = entity_set(pred)

        tp = len(g & p)
        fp = len(p - g)
        fn = len(g - p)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        ex = prf(tp, fp, fn)
        example_f1s.append(ex["f1"])

        if g:
            non_empty_example_f1s.append(ex["f1"])

        if g == p:
            exact_match += 1

        if not g:
            empty_gold_count += 1
            if not p:
                empty_gold_correct += 1

        for label in ENTITY_LABELS:
            g_l = {text for text, typ in g if typ == label}
            p_l = {text for text, typ in p if typ == label}

            label_counts[label]["tp"] += len(g_l & p_l)
            label_counts[label]["fp"] += len(p_l - g_l)
            label_counts[label]["fn"] += len(g_l - p_l)

    micro = prf(total_tp, total_fp, total_fn)

    per_label = {
        label: prf(
            label_counts[label]["tp"],
            label_counts[label]["fp"],
            label_counts[label]["fn"],
        )
        for label in ENTITY_LABELS
    }

    label_macro_f1 = sum(per_label[label]["f1"] for label in ENTITY_LABELS) / len(ENTITY_LABELS)

    example_macro_f1 = (
        sum(example_f1s) / len(example_f1s)
        if example_f1s
        else 0.0
    )

    non_empty_macro_f1 = (
        sum(non_empty_example_f1s) / len(non_empty_example_f1s)
        if non_empty_example_f1s
        else 0.0
    )

    empty_accuracy = (
        empty_gold_correct / empty_gold_count
        if empty_gold_count
        else 0.0
    )

    return {
        "micro": micro,
        "per_label": per_label,
        "macro": {
            "label_macro_f1": label_macro_f1,
            "example_macro_f1": example_macro_f1,
            "non_empty_example_macro_f1": non_empty_macro_f1,
        },
        "exact_match": exact_match / len(golds) if golds else 0.0,
        "empty_gold_count": empty_gold_count,
        "empty_gold_correct": empty_gold_correct,
        "empty_accuracy": empty_accuracy,
    }


# ── Tek Örnek ─────────────────────────────────────────────────────────────────
def process_one(args):
    model, idx, sample = args

    response, latency, request_ok = query_ollama(model, sample["text"])
    pred, parse_ok = parse_entities(response)

    return {
        "idx": idx,
        "latency": latency,
        "request_ok": request_ok,
        "parse_ok": parse_ok,
        "text": sample["text"],
        "gold": sample["gold"],
        "pred": pred,
        "raw_response": response,
    }


# ── Model Değerlendirme ───────────────────────────────────────────────────────
def evaluate_model(model: str, samples: list[dict]) -> dict:
    log.info("")
    log.info("=" * 70)
    log.info(f"Model: {model} | örnek: {len(samples)} | worker: {WORKERS}")
    log.info("=" * 70)

    n = len(samples)
    outputs = [None] * n

    args_list = [(model, i, sample) for i, sample in enumerate(samples)]

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(process_one, args): args[1] for args in args_list}

        pbar = tqdm(total=n, desc=model[:22], unit="ex", ncols=100)

        done = 0
        parse_fail = 0
        request_fail = 0

        for fut in as_completed(futures):
            item = fut.result()
            idx = item["idx"]
            outputs[idx] = item

            done += 1

            if not item["request_ok"]:
                request_fail += 1

            if not item["parse_ok"]:
                parse_fail += 1

            if done % 25 == 0:
                current = [x for x in outputs if x is not None]
                golds = [x["gold"] for x in current]
                preds = [x["pred"] for x in current]
                tmp_metrics = compute_corpus_metrics(golds, preds)
                pbar.set_postfix(
                    {
                        "micro_f1": f"{tmp_metrics['micro']['f1']:.3f}",
                        "parse_fail": parse_fail,
                    }
                )

            pbar.update(1)

        pbar.close()

    golds = [x["gold"] for x in outputs]
    preds = [x["pred"] for x in outputs]
    latencies = [x["latency"] for x in outputs]

    metrics = compute_corpus_metrics(golds, preds)

    parse_failures = sum(1 for x in outputs if not x["parse_ok"])
    request_failures = sum(1 for x in outputs if not x["request_ok"])

    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    total_time = sum(latencies)

    result = {
        "model": model,
        "n_samples": n,
        "parse_failures": parse_failures,
        "parse_failure_rate": parse_failures / n if n else 0.0,
        "request_failures": request_failures,
        "request_failure_rate": request_failures / n if n else 0.0,
        "micro": metrics["micro"],
        "macro": metrics["macro"],
        "per_label": metrics["per_label"],
        "exact_match": metrics["exact_match"],
        "empty_gold_count": metrics["empty_gold_count"],
        "empty_gold_correct": metrics["empty_gold_correct"],
        "empty_accuracy": metrics["empty_accuracy"],
        "avg_latency_sec": avg_latency,
        "total_time_sec": total_time,
        "gpu_used": gpu_info["cuda"],
        "examples": outputs,
    }

    log.info(f"Micro F1      : {result['micro']['f1']:.4f}")
    log.info(f"Precision     : {result['micro']['precision']:.4f}")
    log.info(f"Recall        : {result['micro']['recall']:.4f}")
    log.info(f"Label Macro F1: {result['macro']['label_macro_f1']:.4f}")
    log.info(f"Non-empty Macro F1: {result['macro']['non_empty_example_macro_f1']:.4f}")
    log.info(
        f"PER={result['per_label']['PER']['f1']:.4f} | "
        f"ORG={result['per_label']['ORG']['f1']:.4f} | "
        f"LOC={result['per_label']['LOC']['f1']:.4f}"
    )
    log.info(
        f"Parse hata: {parse_failures}/{n} | "
        f"Request hata: {request_failures}/{n} | "
        f"Boş entity accuracy: {result['empty_accuracy']:.4f}"
    )
    log.info(f"Ort. gecikme: {avg_latency:.2f}s | Toplam latency: {total_time / 60:.1f} dk")

    return result


# ── Kayıt ─────────────────────────────────────────────────────────────────────
def save_result(model: str, result: dict):
    safe = model.replace(":", "_").replace("/", "_")
    path = RESULTS_DIR / f"{safe}_results.json"

    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    log.info(f"Kaydedildi: {path}")


# ── Ollama Kontrol ────────────────────────────────────────────────────────────
def check_ollama():
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        r.raise_for_status()

        models = [m["name"] for m in r.json().get("models", [])]
        log.info(f"Ollama çalışıyor. Yüklü modeller: {models}")
        return models

    except Exception as e:
        log.error(f"Ollama bağlantı hatası: {e}")
        log.error("Ayrı terminalde çalıştır: ollama serve")
        return None


def model_available(model: str, available_models: list[str]) -> bool:
    return any(model == m or model in m for m in available_models)


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    available = check_ollama()
    if available is None:
        sys.exit(1)

    log.info(f"Test verisi yükleniyor: {DATA_PATH}")
    samples = load_test_data(DATA_PATH, max_samples=MAX_SAMPLES)

    log.info(f"Kullanılacak örnek sayısı: {len(samples)}")

    empty_count = sum(1 for s in samples if len(s["gold"]) == 0)
    entity_count = sum(len(s["gold"]) for s in samples)
    log.info(f"Boş entity örnekleri: {empty_count}/{len(samples)}")
    log.info(f"Toplam gold entity: {entity_count}")

    all_results = {}
    overall_t0 = time.time()

    for model in MODELS:
        if not model_available(model, available):
            log.warning(f"Model yüklü değil, atlanıyor: {model}")
            log.warning(f"Yüklemek için: ollama pull {model}")
            continue

        result = evaluate_model(model, samples)
        all_results[model] = result
        save_result(model, result)

        time.sleep(2)

    summary = []

    log.info("")
    log.info("=" * 80)
    log.info("GENEL ÖZET - Micro F1'e göre sıralı")
    log.info("=" * 80)
    log.info(
        f"{'Model':<22} {'MicroF1':>8} {'Prec':>8} {'Recall':>8} "
        f"{'LblMacro':>9} {'PER':>8} {'ORG':>8} {'LOC':>8} {'Parse':>8}"
    )
    log.info("-" * 80)

    for model, r in sorted(
        all_results.items(),
        key=lambda x: x[1]["micro"]["f1"],
        reverse=True,
    ):
        row = {
            "model": model,
            "f1": r["micro"]["f1"],
            "precision": r["micro"]["precision"],
            "recall": r["micro"]["recall"],
            "label_macro_f1": r["macro"]["label_macro_f1"],
            "per_f1": r["per_label"]["PER"]["f1"],
            "org_f1": r["per_label"]["ORG"]["f1"],
            "loc_f1": r["per_label"]["LOC"]["f1"],
            "parse_failure_rate": r["parse_failure_rate"],
            "empty_accuracy": r["empty_accuracy"],
            "total_min": r["total_time_sec"] / 60,
        }
        summary.append(row)

        log.info(
            f"{model:<22} "
            f"{row['f1']:>8.4f} "
            f"{row['precision']:>8.4f} "
            f"{row['recall']:>8.4f} "
            f"{row['label_macro_f1']:>9.4f} "
            f"{row['per_f1']:>8.4f} "
            f"{row['org_f1']:>8.4f} "
            f"{row['loc_f1']:>8.4f} "
            f"{row['parse_failure_rate']:>8.2%}"
        )

    with open(RESULTS_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    total_elapsed = (time.time() - overall_t0) / 60
    log.info(f"Toplam geçen gerçek süre: {total_elapsed:.1f} dakika")

    if summary:
        best = max(summary, key=lambda x: x["f1"])
        log.info(f"En iyi model: {best['model']} | Micro F1: {best['f1']:.4f}")

        with open(RESULTS_DIR / "best_model.txt", "w", encoding="utf-8") as f:
            f.write(best["model"])

    log.info("Sonraki adım: python 02_analyze_results.py")