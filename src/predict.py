import argparse

from fastai.vision.all import load_learner

from src.config import MODEL_PATH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="path to the image to classify")
    args = ap.parse_args()

    learn = load_learner(MODEL_PATH)
    vocab = list(learn.dls.vocab)
    label, _, probs = learn.predict(args.image)
    p_crack = float(probs[vocab.index("Positive")])
    print(f"{args.image}: {label}  (crack probability {p_crack:.3f})")


if __name__ == "__main__":
    main()