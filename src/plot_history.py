import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import RESULTS_DIR


def main():
    df = pd.read_csv(RESULTS_DIR / "history.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))

    a1.plot(df["train_loss"], marker="o", label="train")
    a1.plot(df["valid_loss"], marker="o", label="valid")
    a1.set_title("Loss")
    a1.set_xlabel("epoch (first row = frozen backbone)")
    a1.legend()

    for col in ["accuracy", "f1_score"]:
        if col in df:
            a2.plot(df[col], marker="o", label=col)
    a2.set_title("Validation metrics")
    a2.set_xlabel("epoch")
    a2.legend()

    fig.tight_layout()
    out = RESULTS_DIR / "training_curves.png"
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()