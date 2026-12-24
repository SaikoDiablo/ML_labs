import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from data import BASELINE_MODEL, load_raw_split, normalize
from fgsm import accuracy, fgsm_perturb
from model import OversizedCNN

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
EPSILONS = [0.0, 0.01, 0.02, 0.05, 0.1]


def mix_batch(model, x_raw, y, epsilon, half):
    """First half clean, second half FGSM-perturbed with the current weights."""
    x_clean = x_raw[:half]
    y_clean = y[:half]
    x_adv_input = x_raw[half:].clone().detach().requires_grad_(True)
    y_adv = y[half:]
    logits_adv = model(normalize(x_adv_input))
    loss = F.cross_entropy(logits_adv, y_adv)
    grad = torch.autograd.grad(loss, x_adv_input)[0]
    x_adv = (x_adv_input.detach() + epsilon * grad.sign()).clamp(0.0, 1.0)
    return torch.cat([x_clean, x_adv]), torch.cat([y_clean, y_adv])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--epsilon", type=float, default=0.03)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-batches", type=int, default=120)
    parser.add_argument("--eval-limit", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    RESULTS_DIR.mkdir(exist_ok=True)

    train_images, train_labels = load_raw_split(train=True)
    test_images, test_labels = load_raw_split(train=False)
    test_images = test_images[:args.eval_limit]
    test_labels = test_labels[:args.eval_limit]

    model = OversizedCNN()
    state = torch.load(BASELINE_MODEL, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_images), generator=generator)
        running_loss = 0.0
        correct = 0
        total = 0
        t0 = time.time()
        for step in range(args.max_batches):
            idx = order[step * args.batch_size:(step + 1) * args.batch_size]
            if len(idx) == 0:
                break
            x_raw = train_images[idx]
            y = train_labels[idx]
            if len(x_raw) % 2 == 1:
                x_raw = x_raw[:-1]
                y = y[:-1]
            half = len(x_raw) // 2
            x_mix, y_mix = mix_batch(model, x_raw, y, args.epsilon, half)
            model.train()
            optimizer.zero_grad()
            logits = model(normalize(x_mix))
            loss = F.cross_entropy(logits, y_mix)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(y_mix)
            correct += (logits.argmax(dim=1) == y_mix).sum().item()
            total += len(y_mix)
        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        clean_acc = accuracy(model, test_images, test_labels)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_batch_acc": train_acc,
            "test_clean_acc": clean_acc,
            "seconds": round(time.time() - t0, 1),
        })
        print(
            f"epoch {epoch}/{args.epochs}: loss {train_loss:.4f} train_acc {train_acc:.4f} "
            f"test_clean {clean_acc:.4f} [{time.time() - t0:.1f}s]",
            flush=True,
        )

    model.eval()
    torch.save(model.state_dict(), RESULTS_DIR / "robust_model.pth")

    robust_rows = []
    for eps in EPSILONS:
        t0 = time.time()
        if eps == 0.0:
            acc = accuracy(model, test_images, test_labels)
        else:
            adv = fgsm_perturb(model, test_images, test_labels, eps)
            acc = accuracy(model, adv, test_labels)
        robust_rows.append({"model": "adversarial", "epsilon": eps, "accuracy": acc, "n_test": len(test_labels)})
        print(f"adversarial model eps={eps}: acc {acc:.4f} [{time.time() - t0:.1f}s]", flush=True)

    baseline_path = RESULTS_DIR / "fgsm_baseline.json"
    if baseline_path.exists():
        baseline_rows = json.loads(baseline_path.read_text(encoding="utf-8"))["rows"]
    else:
        baseline_rows = []

    all_rows = baseline_rows + robust_rows
    if all_rows:
        keys = ["model", "epsilon", "accuracy", "n_test"]
        with open(RESULTS_DIR / "fgsm_tradeoff.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for row in all_rows:
                writer.writerow({k: row[k] for k in keys})

    summary = {
        "method": "FGSM adversarial fine-tuning from the Lab 8 baseline",
        "args": vars(args),
        "seed": args.seed,
        "test_images": len(test_labels),
        "eval_note": "first N Fashion-MNIST test images (CPU budget), same subset for baseline and adversarial model",
        "epsilons": EPSILONS,
        "history": history,
        "robust_rows": robust_rows,
    }
    with open(RESULTS_DIR / "adversarial_training.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if baseline_rows:
        plt.figure(figsize=(7, 5))
        for name, label, style in [
            ("baseline", "Baseline (clean-trained)", "o-"),
            ("adversarial", "Adversarial-trained", "s-"),
        ]:
            pts = [r for r in all_rows if r["model"] == name]
            if not pts:
                continue
            plt.plot(
                [r["epsilon"] for r in pts],
                [r["accuracy"] * 100 for r in pts],
                style,
                linewidth=2,
                label=label,
            )
            for r in pts:
                plt.annotate(
                    f"{r['accuracy'] * 100:.1f}",
                    (r["epsilon"], r["accuracy"] * 100),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=8,
                )
        plt.xlabel("FGSM epsilon")
        plt.ylabel("Test accuracy (%)")
        plt.title("Clean vs robust accuracy: FGSM attack and adversarial training")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "adversarial_tradeoff.png", dpi=150)
        plt.close()
    print("saved results/robust_model.pth, fgsm_tradeoff.csv, adversarial_training.json, adversarial_tradeoff.png")


if __name__ == "__main__":
    main()
