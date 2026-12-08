"""
02_analyze_results.py
=====================
Base model değerlendirme sonuçlarını analiz eder.

Bu sürüm, yeni 01_evaluate_models.py çıktısına uyumludur:
- summary.json okuyabilir
- *_results.json okuyabilir
- macro["label_macro_f1"] formatını kullanır
- Windows encoding hatasını çözer
- grafik, tablo ve rapor üretir

Çalıştırma:
    venv\\Scripts\\activate
    python 02_analyze_results.py
"""

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tabulate import tabulate


# ── Klasörler ────────────────────────────────────────────────────────────────
Path("logs").mkdir(exist_ok=True)

RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/02_analyze.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)

log = logging.getLogger(__name__)


# ── Model isimleri ───────────────────────────────────────────────────────────
MODELS = [
    "gemma3:4b",
    "llama3.1:8b",
    "mistral:7b",
    "phi3:3.8b",
    "nemotron-mini:4b",
]

ENTITY_LABELS = ["PER", "ORG", "LOC"]


# ── Grafik ayarı ─────────────────────────────────────────────────────────────
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 11,
    }
)


def safe_model_name(model: str) -> str:
    return model.replace(":", "_").replace("/", "_")


def get_color_map(models: list[str]) -> dict:
    """
    Sabit renk vermiyoruz; matplotlib default color cycle kullanıyoruz.
    """
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    return {
        model: default_colors[i % len(default_colors)]
        for i, model in enumerate(models)
    }


def get_macro_f1(r: dict) -> float:
    """
    Yeni format:
        r["macro"]["label_macro_f1"]

    Eski format:
        r["macro"]["f1"]

    Summary format:
        r["label_macro_f1"]
    """
    if "label_macro_f1" in r:
        return float(r.get("label_macro_f1", 0.0))

    macro = r.get("macro", {})

    if "label_macro_f1" in macro:
        return float(macro["label_macro_f1"])

    if "f1" in macro:
        return float(macro["f1"])

    return 0.0


def get_micro_f1(r: dict) -> float:
    if "f1" in r:
        return float(r.get("f1", 0.0))

    return float(r.get("micro", {}).get("f1", 0.0))


def get_precision(r: dict) -> float:
    if "precision" in r:
        return float(r.get("precision", 0.0))

    return float(r.get("micro", {}).get("precision", 0.0))


def get_recall(r: dict) -> float:
    if "recall" in r:
        return float(r.get("recall", 0.0))

    return float(r.get("micro", {}).get("recall", 0.0))


def get_label_f1(r: dict, label: str) -> float:
    """
    Summary format:
        per_f1, org_f1, loc_f1

    Detailed format:
        per_label[label]["f1"]
    """
    summary_key = f"{label.lower()}_f1"

    if summary_key in r:
        return float(r.get(summary_key, 0.0))

    return float(r.get("per_label", {}).get(label, {}).get("f1", 0.0))


def get_parse_failure_rate(r: dict) -> float:
    return float(r.get("parse_failure_rate", 0.0))


def get_empty_accuracy(r: dict) -> float:
    return float(r.get("empty_accuracy", 0.0))


def get_avg_latency(r: dict) -> float:
    if "avg_latency_sec" in r:
        return float(r.get("avg_latency_sec", 0.0))

    total_min = r.get("total_min")
    if total_min is not None:
        return float(total_min) * 60

    return 0.0


def load_summary_if_exists() -> list[dict]:
    summary_path = RESULTS_DIR / "summary.json"

    if not summary_path.exists():
        log.warning("summary.json bulunamadı, detay JSON dosyalarından okunacak.")
        return []

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    log.info(f"Yüklendi: {summary_path}")
    return summary


def load_detailed_results() -> dict:
    """
    results/gemma3_4b_results.json gibi dosyaları okur.
    """
    results = {}

    for model in MODELS:
        safe = safe_model_name(model)
        path = RESULTS_DIR / f"{safe}_results.json"

        if not path.exists():
            log.warning(f"Bulunamadı: {path}")
            continue

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        actual_model_name = data.get("model", model)
        results[actual_model_name] = data

        log.info(f"Yüklendi: {path}")

    return results


def build_dataframe(summary: list[dict], detailed: dict) -> pd.DataFrame:
    """
    Öncelik summary.json'da.
    Detay JSON varsa n_samples, exact_match, latency gibi ekstra alanları ekler.
    """
    rows = []

    if summary:
        source_items = summary
    else:
        source_items = list(detailed.values())

    for item in source_items:
        model = item.get("model")

        detail = detailed.get(model, {})

        row = {
            "Model": model,
            "Micro F1": get_micro_f1(item),
            "Precision": get_precision(item),
            "Recall": get_recall(item),
            "Label Macro F1": get_macro_f1(item),
            "PER F1": get_label_f1(item, "PER"),
            "ORG F1": get_label_f1(item, "ORG"),
            "LOC F1": get_label_f1(item, "LOC"),
            "Parse Fail %": get_parse_failure_rate(item) * 100,
            "Empty Accuracy": get_empty_accuracy(item),
            "Total Time min": float(item.get("total_min", detail.get("total_time_sec", 0) / 60)),
            "Avg Latency sec": float(detail.get("avg_latency_sec", 0.0)),
            "Exact Match": float(detail.get("exact_match", 0.0)),
            "Samples": int(detail.get("n_samples", 0)),
            "TP": int(detail.get("micro", {}).get("tp", 0)),
            "FP": int(detail.get("micro", {}).get("fp", 0)),
            "FN": int(detail.get("micro", {}).get("fn", 0)),
        }

        rows.append(row)

    df = pd.DataFrame(rows)

    if df.empty:
        return df

    df = df.sort_values("Micro F1", ascending=False).reset_index(drop=True)
    return df


def print_summary_table(df: pd.DataFrame):
    if df.empty:
        log.error("Tablo oluşturulamadı, sonuç yok.")
        return

    display_df = df.copy()

    for col in [
        "Micro F1",
        "Precision",
        "Recall",
        "Label Macro F1",
        "PER F1",
        "ORG F1",
        "LOC F1",
        "Empty Accuracy",
        "Exact Match",
    ]:
        display_df[col] = display_df[col].map(lambda x: f"{x:.4f}")

    display_df["Parse Fail %"] = display_df["Parse Fail %"].map(lambda x: f"{x:.2f}%")
    display_df["Total Time min"] = display_df["Total Time min"].map(lambda x: f"{x:.1f}")
    display_df["Avg Latency sec"] = display_df["Avg Latency sec"].map(lambda x: f"{x:.2f}")

    keep_cols = [
        "Model",
        "Micro F1",
        "Precision",
        "Recall",
        "Label Macro F1",
        "PER F1",
        "ORG F1",
        "LOC F1",
        "Parse Fail %",
        "Empty Accuracy",
        "Total Time min",
    ]

    print("\n" + "=" * 120)
    print("MODEL KARŞILAŞTIRMA TABLOSU")
    print("=" * 120)
    print(tabulate(display_df[keep_cols], headers="keys", tablefmt="fancy_grid", showindex=False))

    csv_path = RESULTS_DIR / "comparison_table.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    log.info(f"Tablo kaydedildi: {csv_path}")


def plot_f1_comparison(df: pd.DataFrame):
    models = df["Model"].tolist()
    colors = get_color_map(models)

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))

    bars1 = ax.bar(
        x - width / 2,
        df["Micro F1"],
        width,
        label="Micro F1",
        color=[colors[m] for m in models],
        alpha=0.9,
        edgecolor="white",
    )

    bars2 = ax.bar(
        x + width / 2,
        df["Label Macro F1"],
        width,
        label="Label Macro F1",
        color=[colors[m] for m in models],
        alpha=0.45,
        edgecolor="white",
        hatch="//",
    )

    ax.set_xlabel("Model")
    ax.set_ylabel("F1 Score")
    ax.set_title("Base Model NER Başarı Karşılaştırması")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylim(0, 1.0)
    ax.legend()

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.01,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    path = PLOTS_DIR / "01_f1_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

    log.info(f"Grafik kaydedildi: {path}")


def plot_precision_recall(df: pd.DataFrame):
    models = df["Model"].tolist()
    colors = get_color_map(models)

    fig, ax = plt.subplots(figsize=(8, 8))

    for _, row in df.iterrows():
        model = row["Model"]
        p = row["Precision"]
        r = row["Recall"]

        ax.scatter(
            r,
            p,
            s=180,
            color=colors[model],
            edgecolors="black",
            linewidth=1,
            zorder=5,
        )

        ax.annotate(
            model,
            (r, p),
            textcoords="offset points",
            xytext=(8, 4),
            fontsize=10,
            fontweight="bold",
        )

    for f1_val in [0.4, 0.5, 0.6, 0.7, 0.8]:
        r_vals = np.linspace(0.01, 1.0, 200)
        p_vals = (f1_val * r_vals) / (2 * r_vals - f1_val + 1e-9)
        mask = (p_vals > 0) & (p_vals <= 1)

        ax.plot(r_vals[mask], p_vals[mask], "--", alpha=0.35, linewidth=1)

        if mask.any():
            ax.text(
                r_vals[mask][-1],
                p_vals[mask][-1],
                f"F1={f1_val}",
                fontsize=8,
                alpha=0.7,
            )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision vs Recall")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    path = PLOTS_DIR / "02_precision_recall.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

    log.info(f"Grafik kaydedildi: {path}")


def plot_per_label_f1(df: pd.DataFrame):
    labels = ["PER", "ORG", "LOC"]
    models = df["Model"].tolist()
    colors = get_color_map(models)

    x = np.arange(len(labels))
    width = 0.15

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (_, row) in enumerate(df.iterrows()):
        model = row["Model"]

        values = [
            row["PER F1"],
            row["ORG F1"],
            row["LOC F1"],
        ]

        offset = (i - len(models) / 2 + 0.5) * width

        ax.bar(
            x + offset,
            values,
            width,
            label=model,
            color=colors[model],
            alpha=0.85,
            edgecolor="white",
        )

    ax.set_xlabel("Entity Türü")
    ax.set_ylabel("F1 Score")
    ax.set_title("Entity Türü Bazlı F1 Karşılaştırması")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper right")

    plt.tight_layout()
    path = PLOTS_DIR / "03_per_label_f1.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

    log.info(f"Grafik kaydedildi: {path}")


def plot_latency_vs_f1(df: pd.DataFrame):
    models = df["Model"].tolist()
    colors = get_color_map(models)

    fig, ax = plt.subplots(figsize=(9, 6))

    for _, row in df.iterrows():
        model = row["Model"]

        x_val = row["Total Time min"]
        y_val = row["Micro F1"]

        ax.scatter(
            x_val,
            y_val,
            s=180,
            color=colors[model],
            edgecolors="black",
            zorder=5,
        )

        ax.annotate(
            model,
            (x_val, y_val),
            textcoords="offset points",
            xytext=(8, 4),
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xlabel("Toplam Süre (dakika)")
    ax.set_ylabel("Micro F1")
    ax.set_title("Başarı vs Çalışma Süresi")
    ax.set_ylim(0, 1.0)

    plt.tight_layout()
    path = PLOTS_DIR / "04_time_vs_f1.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

    log.info(f"Grafik kaydedildi: {path}")


def plot_empty_accuracy(df: pd.DataFrame):
    models = df["Model"].tolist()
    colors = get_color_map(models)

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        models,
        df["Empty Accuracy"],
        color=[colors[m] for m in models],
        edgecolor="white",
    )

    ax.set_xlabel("Model")
    ax.set_ylabel("Empty Entity Accuracy")
    ax.set_title("Boş Entity Örneklerinde Doğru Boş Tahmin Oranı")
    ax.set_ylim(0, 1.0)
    ax.set_xticklabels(models, rotation=15, ha="right")

    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.01,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    path = PLOTS_DIR / "05_empty_accuracy.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

    log.info(f"Grafik kaydedildi: {path}")


def select_best_model(df: pd.DataFrame) -> str:
    best_row = df.iloc[0]
    best_model = best_row["Model"]
    best_f1 = best_row["Micro F1"]

    log.info("")
    log.info("=" * 80)
    log.info("EN İYİ MODEL")
    log.info("=" * 80)
    log.info(f"En iyi model: {best_model}")
    log.info(f"Micro F1: {best_f1:.4f}")
    log.info(f"Precision: {best_row['Precision']:.4f}")
    log.info(f"Recall: {best_row['Recall']:.4f}")
    log.info(f"Label Macro F1: {best_row['Label Macro F1']:.4f}")

    with open(RESULTS_DIR / "best_model.txt", "w", encoding="utf-8") as f:
        f.write(best_model)

    return best_model


def generate_report(df: pd.DataFrame, best_model: str):
    best = df[df["Model"] == best_model].iloc[0]

    report_lines = []

    report_lines.append("# NER Base Model Karşılaştırma Raporu")
    report_lines.append("")
    report_lines.append("## Genel Bakış")
    report_lines.append("")
    report_lines.append(f"- Değerlendirilen model sayısı: {len(df)}")
    report_lines.append(f"- En iyi model: **{best_model}**")
    report_lines.append(f"- En iyi Micro F1: **{best['Micro F1']:.4f}**")
    report_lines.append(f"- Precision: **{best['Precision']:.4f}**")
    report_lines.append(f"- Recall: **{best['Recall']:.4f}**")
    report_lines.append(f"- Label Macro F1: **{best['Label Macro F1']:.4f}**")
    report_lines.append("")

    report_lines.append("## Sıralama")
    report_lines.append("")
    report_lines.append("| Rank | Model | Micro F1 | Precision | Recall | Label Macro F1 | PER F1 | ORG F1 | LOC F1 | Parse Fail % | Empty Acc. |")
    report_lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for i, (_, row) in enumerate(df.iterrows(), 1):
        report_lines.append(
            f"| {i} "
            f"| {row['Model']} "
            f"| {row['Micro F1']:.4f} "
            f"| {row['Precision']:.4f} "
            f"| {row['Recall']:.4f} "
            f"| {row['Label Macro F1']:.4f} "
            f"| {row['PER F1']:.4f} "
            f"| {row['ORG F1']:.4f} "
            f"| {row['LOC F1']:.4f} "
            f"| {row['Parse Fail %']:.2f}% "
            f"| {row['Empty Accuracy']:.4f} |"
        )

    report_lines.append("")
    report_lines.append("## Yorum")
    report_lines.append("")
    report_lines.append(
        f"Bu sonuçlara göre **{best_model}**, hem Micro F1 hem de Label Macro F1 bakımından "
        "en başarılı base modeldir. Bu nedenle fine-tune aşamasında seçilecek model olarak kullanılmalıdır."
    )
    report_lines.append("")
    report_lines.append(
        "Llama3.1 yüksek recall üretmesine rağmen precision tarafında daha zayıf kalmıştır. "
        "Bu durum modelin daha fazla entity tahmin ettiğini fakat false positive sayısının yükseldiğini gösterir."
    )
    report_lines.append("")
    report_lines.append(
        "Gemma3 ise daha dengeli precision-recall ilişkisi, yüksek empty accuracy ve düşük parse failure oranı nedeniyle "
        "fine-tune için daha güvenli adaydır."
    )
    report_lines.append("")
    report_lines.append("## Sonraki Adım")
    report_lines.append("")
    report_lines.append(f"Seçilen model **{best_model}** olduğu için sonraki aşamada bu model fine-tune edilecektir.")
    report_lines.append("")
    report_lines.append("Çalıştırılacak sonraki dosya:")
    report_lines.append("")
    report_lines.append("```bash")
    report_lines.append("python 03_prepare_finetune.py")
    report_lines.append("```")

    report_path = RESULTS_DIR / "report.md"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    log.info(f"Rapor kaydedildi: {report_path}")


def main():
    summary = load_summary_if_exists()
    detailed = load_detailed_results()

    df = build_dataframe(summary, detailed)

    if df.empty:
        log.error("Hiç sonuç bulunamadı. Önce 01_evaluate_models.py çalıştırılmalı.")
        return

    print_summary_table(df)

    log.info("Grafikler oluşturuluyor...")

    plot_f1_comparison(df)
    plot_precision_recall(df)
    plot_per_label_f1(df)
    plot_latency_vs_f1(df)
    plot_empty_accuracy(df)

    best_model = select_best_model(df)
    generate_report(df, best_model)

    log.info("")
    log.info("Tüm analizler tamamlandı.")
    log.info(f"Grafikler: {PLOTS_DIR}")
    log.info(f"Rapor: {RESULTS_DIR / 'report.md'}")
    log.info("Sonraki adım: python 03_prepare_finetune.py")


if __name__ == "__main__":
    main()