import pandas as pd

from src.config import RESULTS_DIR
from src.plotting import save_gallery


def main():
    df = pd.read_csv(RESULTS_DIR / "external_predictions.csv")
    wrong = df[df.y_true != df.y_pred]
    print(f"{len(wrong)} wrong out of {len(df)}")

    groups = {
        "missed_cracks": wrong[wrong.y_true == "Positive"],
        "false_alarms": wrong[wrong.y_true == "Negative"],
    }
    for name, sub in groups.items():
        sub = sub.sort_values("p_crack", ascending=(name == "missed_cracks")).head(12)
        titles = [f"crack prob {p:.2f}" for p in sub.p_crack]
        save_gallery(sub.path.tolist(), titles, RESULTS_DIR / f"external_{name}.png")


if __name__ == "__main__":
    main()