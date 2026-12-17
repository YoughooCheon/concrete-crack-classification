import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

from src.config import RESULTS_DIR
from src.evaluate import get_valid_predictions, load_trained, parse_limit


def main():
    pred = get_valid_predictions(load_trained(parse_limit()))
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        pred["y_true"], pred["y_pred"], labels=pred["vocab"],
        cmap="Blues", ax=ax, values_format="d",
    )
    ax.set_title("Confusion matrix (validation)")
    out = RESULTS_DIR / "confusion_matrix.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()