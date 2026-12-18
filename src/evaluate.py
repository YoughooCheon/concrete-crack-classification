import argparse
import json

from fastai.vision.all import Normalize, imagenet_stats, load_learner
from sklearn.metrics import classification_report

from src.config import MODEL_PATH, RESULTS_DIR
from src.data import get_dls


def parse_limit():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="must match the value used for training to get the same validation set")
    return ap.parse_args().limit


def load_trained(limit=None):
    dls = get_dls(limit=limit)
    dls.add_tfms([Normalize.from_stats(*imagenet_stats)], "after_batch")
    learn = load_learner(MODEL_PATH)
    learn.dls = dls
    return learn


def get_valid_predictions(learn):
    probs, targs = learn.get_preds()          # whole validation set
    vocab = list(learn.dls.vocab)
    return {
        "paths": list(learn.dls.valid_ds.items),
        "probs": probs,
        "y_true": [vocab[int(i)] for i in targs],
        "y_pred": [vocab[int(i)] for i in probs.argmax(dim=1)],
        "vocab": vocab,
    }


def main():
    learn = load_trained(parse_limit())
    pred = get_valid_predictions(learn)

    text = classification_report(pred["y_true"], pred["y_pred"], digits=4)
    print(text)
    (RESULTS_DIR / "metrics.txt").write_text(text)

    as_dict = classification_report(pred["y_true"], pred["y_pred"], output_dict=True)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(as_dict, indent=2))
    print("saved metrics.txt / metrics.json")


if __name__ == "__main__":
    main()