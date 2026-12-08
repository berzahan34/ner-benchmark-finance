#!/bin/bash
# =====================================================
# 00_setup.sh - Proje kurulum scripti
# =====================================================
# Çalıştırma: bash 00_setup.sh

set -e  # Hata olursa dur

echo "======================================"
echo " NER Proje Kurulumu Başlıyor..."
echo "======================================"

# --- 1. Klasörleri oluştur ---
mkdir -p data results models logs

# --- 2. data/ klasörüne JSONL dosyalarını kopyala ---
# (train.jsonl, test.jsonl, valid.jsonl dosyalarını data/ altına koyun)
echo "[INFO] data/ klasörü hazır. train.jsonl, test.jsonl, valid.jsonl dosyalarını data/ altına kopyalayın."

# --- 3. Python venv oluştur ---
echo "[INFO] Python sanal ortamı oluşturuluyor..."
python3 -m venv venv
source venv/bin/activate

# --- 4. Gerekli paketleri kur ---
echo "[INFO] Paketler kuruluyor..."
pip install --upgrade pip

# Temel paketler
pip install requests tqdm numpy pandas scikit-learn seaborn matplotlib

# Fine-tune için
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers datasets peft accelerate bitsandbytes
pip install sentencepiece protobuf

# Raporlama
pip install tabulate openpyxl

echo ""
echo "======================================"
echo " Kurulum tamamlandı!"
echo "======================================"
echo ""
echo "Sonraki adımlar:"
echo "  1. source venv/bin/activate"
echo "  2. Ollama modellerini çek:"
echo "     ollama pull gemma3:4b"
echo "     ollama pull llama3.1:8b"
echo "     ollama pull mistral:7b"
echo "     ollama pull phi3:3.8b"
echo "     ollama pull nemotron-mini:4b"
echo "  3. python 01_evaluate_models.py"
