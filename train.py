import argparse
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from dataset import ViolenceVideoDataset
from model import ViolenceClassifier


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune the video classifier.")
    parser.add_argument("--data-root", default="Dataset")
    parser.add_argument(
        "--initial-checkpoint",
        default="checkpoints/best_model.pth",
        help="Checkpoint to continue fine-tuning from.",
    )
    parser.add_argument(
        "--output-checkpoint",
        default="checkpoints/fine_tuned_model.pth",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--include-rlvs",
        action="store_true",
        help="Add the Real Life Violence Situations videos under Dataset.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive.")

    initial_checkpoint = Path(args.initial_checkpoint)
    if not initial_checkpoint.is_file():
        raise FileNotFoundError(
            f"Initial checkpoint not found: {initial_checkpoint}"
        )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    train_loader = DataLoader(
        ViolenceVideoDataset("train", root=args.data_root, include_rlvs=args.include_rlvs),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        ViolenceVideoDataset("val", root=args.data_root, include_rlvs=args.include_rlvs),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = ViolenceClassifier().to(device)
    model.load_state_dict(
        torch.load(initial_checkpoint, map_location=device)
    )

    # Keep early layers fixed; adapt the final video block and classifier.
    for parameter in model.network.parameters():
        parameter.requires_grad = False
    for parameter in model.network.layer4.parameters():
        parameter.requires_grad = True
    for parameter in model.network.fc.parameters():
        parameter.requires_grad = True

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        [
            {"params": model.network.layer4.parameters(), "lr": 0.00001},
            {"params": model.network.fc.parameters(), "lr": 0.0001},
        ]
    )

    output_checkpoint = Path(args.output_checkpoint)
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_val_accuracy = -1.0

    for epoch in range(args.epochs):
        print(f"\nStarting epoch {epoch + 1}/{args.epochs}...", flush=True)

        model.train()
        model.network.eval()  # Keep frozen batch-normalization statistics fixed.

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_index, (videos, labels) in enumerate(train_loader, start=1):
            videos = videos.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(videos)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * labels.size(0)
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_total += labels.size(0)

            if batch_index % 50 == 0:
                print(
                    f"  Training batch {batch_index}/{len(train_loader)}",
                    flush=True,
                )

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for videos, labels in val_loader:
                videos = videos.to(device)
                labels = labels.to(device)

                logits = model(videos)
                loss = criterion(logits, labels)

                val_loss += loss.item() * labels.size(0)
                val_correct += (logits.argmax(dim=1) == labels).sum().item()
                val_total += labels.size(0)

        train_accuracy = train_correct / train_total
        val_accuracy = val_correct / val_total

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"train loss: {train_loss / train_total:.4f} | "
            f"train accuracy: {train_accuracy:.1%} | "
            f"val loss: {val_loss / val_total:.4f} | "
            f"val accuracy: {val_accuracy:.1%}",
            flush=True,
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), output_checkpoint)
            print(f"Saved best model to {output_checkpoint}.", flush=True)

    print(f"\nBest validation accuracy: {best_val_accuracy:.1%}")


if __name__ == "__main__":
    main()
