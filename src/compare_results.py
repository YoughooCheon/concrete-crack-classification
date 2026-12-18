import json

from src.config import RESULTS_DIR


def row(name, m):
    pos = m["Positive"]
    return (f"| {name} | {m['accuracy']:.4f} | {pos['precision']:.4f} | "
            f"{pos['recall']:.4f} | {pos['f1-score']:.4f} |")


def main():
    metu = json.loads((RESULTS_DIR / "metrics.json").read_text())
    ext = json.loads((RESULTS_DIR / "external_metrics.json").read_text())

    lines = [
        "| Dataset | Accuracy | Precision (crack) | Recall (crack) | F1 (crack) |",
        "|---|---|---|---|---|",
        row("METU validation", metu),
        row("External test", ext),
    ]
    text = "\n".join(lines)
    print(text)
    (RESULTS_DIR / "summary.md").write_text(text + "\n")


if __name__ == "__main__":
    main()