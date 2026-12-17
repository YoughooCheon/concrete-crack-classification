from src.config import RESULTS_DIR
from src.evaluate import get_valid_predictions, load_trained, parse_limit
from src.plotting import save_gallery


def main():
    pred = get_valid_predictions(load_trained(parse_limit()))
    conf = pred["probs"].max(dim=1).values
    wrong = [i for i, (t, p) in enumerate(zip(pred["y_true"], pred["y_pred"])) if t != p]
    print(f"{len(wrong)} wrong out of {len(pred['paths'])}")

    wrong.sort(key=lambda i: float(conf[i]), reverse=True)
    wrong = wrong[:12]
    titles = [f"true: {pred['y_true'][i]}\npred: {pred['y_pred'][i]} ({float(conf[i]):.2f})"
              for i in wrong]
    save_gallery([pred["paths"][i] for i in wrong], titles, RESULTS_DIR / "errors.png")


if __name__ == "__main__":
    main()