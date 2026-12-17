import random

from src.config import RESULTS_DIR, SEED
from src.evaluate import get_valid_predictions, load_trained, parse_limit
from src.plotting import save_gallery


def main(per_class=4):
    pred = get_valid_predictions(load_trained(parse_limit()))
    conf = pred["probs"].max(dim=1).values
    rng = random.Random(SEED)

    chosen = []
    for cls in pred["vocab"]:
        idx = [i for i, (t, p) in enumerate(zip(pred["y_true"], pred["y_pred"]))
               if t == p == cls]
        chosen += rng.sample(idx, min(per_class, len(idx)))

    titles = [f"{pred['y_true'][i]} ({float(conf[i]):.2f})" for i in chosen]
    save_gallery([pred["paths"][i] for i in chosen], titles,
                 RESULTS_DIR / "correct_examples.png")


if __name__ == "__main__":
    main()