# NER Karşılaştırma Projesi - Çalıştırma Kılavuzu

## Proje Özeti
Bu proje, finansal metinlerde 5 farklı LLM modelinin NER (Named Entity Recognition)
performansını karşılaştırır. En başarılı modeli QLoRA ile fine-tune eder ve
fine-tune etkisini ölçer.

---

## Klasör Yapısı
```
ner_project/
├── data/
│   ├── train.jsonl          ← Buraya koy
│   ├── test.jsonl           ← Buraya koy
│   ├── valid.jsonl          ← Buraya koy
│   └── finetune/            ← Otomatik oluşur
├── results/
│   ├── plots/               ← Grafikler
│   ├── summary.json
│   └── *.json
├── models/
│   └── *_finetuned/         ← Fine-tune modeli
├── logs/
├── 00_setup.sh
├── 01_evaluate_models.py
├── 02_analyze_results.py
├── 03_prepare_finetune.py
├── 04_finetune.py
└── 05_compare_finetune.py
```

---

## Adım Adım Çalıştırma

### Ön Koşullar
- Python 3.10+
- [Ollama](https://ollama.ai/) kurulu ve çalışıyor
- CUDA destekli GPU (fine-tune için, 8GB+ VRAM önerilir)

---

### ADIM 0 — Kurulum
```bash
bash 00_setup.sh
source venv/bin/activate
```

### ADIM 0b — Ollama Modellerini Çek
```bash
# Ollama'yı başlat (ayrı terminalde)
ollama serve

# Modelleri çek
ollama pull gemma3:4b
ollama pull llama3.1:8b
ollama pull mistral:7b
ollama pull phi3:3.8b
ollama pull nemotron-mini:4b
```

### ADIM 0c — JSONL Dosyalarını Koy
```bash
cp /path/to/train.jsonl data/
cp /path/to/test.jsonl  data/
cp /path/to/valid.jsonl data/
```

---

### ADIM 1 — 5 Modeli Değerlendir
```bash
python 01_evaluate_models.py
```
**Çıktılar:**
- `results/<model>_results.json` — Her model için detaylı sonuçlar
- `results/summary.json` — Özet tablo
- `results/best_model.txt` — En iyi model adı
- `logs/01_evaluate.log`

**Not:** MAX_SAMPLES = 200 (hız için). Tam değerlendirme için `None` yapın.

---

### ADIM 2 — Sonuçları Analiz Et
```bash
python 02_analyze_results.py
```
**Çıktılar:**
- `results/plots/01_f1_comparison.png`
- `results/plots/02_precision_recall.png`
- `results/plots/03_per_label_f1.png`
- `results/plots/04_latency_vs_f1.png`
- `results/plots/05_radar_chart.png`
- `results/comparison_table.csv`
- `results/report.md`

---

### ADIM 3 — Fine-Tune Verisini Hazırla
```bash
python 03_prepare_finetune.py
```
**Çıktılar:**
- `data/finetune/ner_dataset/` — HuggingFace dataset
- `data/finetune/train_formatted.jsonl`
- `results/finetune_config.json`

**Not:** HuggingFace token gerekebilir:
```bash
huggingface-cli login
```

---

### ADIM 4 — Fine-Tune Et
```bash
python 04_finetune.py
```
**Çıktılar:**
- `models/<model>_finetuned/` — LoRA adaptörü + model ağırlıkları
- `models/<model>_finetuned/train_metrics.json`

**GPU Gereksinimleri:**
| Model     | Min VRAM |
|-----------|----------|
| ~3.8B     | 4-5 GB   |
| ~7-8B     | 6-8 GB   |

GPU yoksa Google Colab/Kaggle kullanılabilir.

---

### ADIM 5 — Fine-Tune Karşılaştır
```bash
python 05_compare_finetune.py
```
**Çıktılar:**
- `results/plots/06_finetune_comparison.png`
- `results/plots/07_improvement.png`
- `results/finetune_comparison.csv`
- `results/finetuned_results.json`

---

## Parametre Ayarları

### 01_evaluate_models.py
```python
MAX_SAMPLES = 200    # None = tüm test seti
OLLAMA_URL  = "http://localhost:11434/api/generate"
```

### 04_finetune.py
```python
TRAINING_ARGS.num_train_epochs            = 3
TRAINING_ARGS.per_device_train_batch_size = 2
TRAINING_ARGS.learning_rate               = 2e-4
QLORA_CONFIG.r                            = 16
```

---

## Veri Formatı (JSONL)
```json
{
  "messages": [
    {"role": "user", "content": "Extract NER as JSON. Labels: PER, ORG, LOC. Text: ..."},
    {"role": "assistant", "content": "{\"entities\": [{\"text\": \"...\", \"type\": \"PER\", \"start\": 0, \"end\": 5}]}"}
  ]
}
```

---

## Olası Sorunlar

### Ollama bağlanamıyor
```bash
ollama serve  # Ayrı terminalde çalıştır
```

### CUDA out of memory
```python
# 04_finetune.py'de:
per_device_train_batch_size = 1   # Azalt
gradient_accumulation_steps = 16  # Artır
```

### HuggingFace 401 Hatası
```bash
huggingface-cli login
# Token: https://huggingface.co/settings/tokens
```

### Model bulunamadı
```bash
ollama list  # Yüklü modelleri gör
ollama pull <model_adı>
```
