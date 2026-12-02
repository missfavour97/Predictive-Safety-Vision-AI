import argparse
import torch
from torch.utils.data import DataLoader
from dataset import ViolenceVideoDataset
from model import ViolenceClassifier


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the classifier and show its confusion matrix."
    )
    parser.add_argument("--data-root", default="Dataset")
    parser.add_argument(
        "--include-rlvs",
        action="store_true",
        help="Include the deterministic RLVS split under Dataset.",
    )
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--checkpoint", default="checkpoints/fine_tuned_model.pth"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    loader = DataLoader(
        ViolenceVideoDataset(
            args.split, root=args.data_root, include_rlvs=args.include_rlvs
        ),
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    model = ViolenceClassifier().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    # Rows are actual labels; columns are predicted labels.
    matrix = torch.zeros((2, 2), dtype=torch.long)

    with torch.no_grad():
        for videos, labels in loader:
            predictions = model(videos.to(device)).argmax(dim=1).cpu()
            labels = labels.cpu()
            for actual, predicted in zip(labels, predictions):
                matrix[actual, predicted] += 1

    tn, fp = matrix[0, 0].item(), matrix[0, 1].item()
    fn, tp = matrix[1, 0].item(), matrix[1, 1].item()

    fight_recall = tp / (tp + fn) if tp + fn else 0
    fight_precision = tp / (tp + fp) if tp + fp else 0
    accuracy = (tp + tn) / matrix.sum().item()

    print(f"Split: {args.split}")
    print("Confusion matrix (rows = actual, columns = predicted)")
    print("                 Pred NonFight   Pred Fight")
    print(f"Actual NonFight       {tn:4}          {fp:4}")
    print(f"Actual Fight          {fn:4}          {tp:4}")
    print(f"Accuracy:        {accuracy:.1%}")
    print(f"Fight recall:    {fight_recall:.1%}  (actual fights detected)")
    print(f"Fight precision: {fight_precision:.1%}  (fight predictions that are correct)")


if __name__ == "__main__":
    main()
