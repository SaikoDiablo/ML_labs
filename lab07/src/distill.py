import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import evaluate


def distillation_loss(student_logits, teacher_logits, labels, T=4.0, alpha=0.5):
    ce = F.cross_entropy(student_logits, labels)
    # KL(softmax(teacher/T) || softmax(student/T)) in common notation; PyTorch KLDivLoss expects log-probs as input
    p_t = F.log_softmax(student_logits / T, dim=1)
    p_s = F.softmax(teacher_logits / T, dim=1)
    kl = F.kl_div(p_t, p_s, reduction="batchmean") * (T * T)
    return alpha * ce + (1.0 - alpha) * kl


def train_student(student, train_loader, val_loader, device, teacher=None, epochs=10, lr=1e-3, T=4.0, alpha=0.5, max_train_batches=None):
    student.to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    if teacher is not None:
        teacher.to(device)
        teacher.eval()

    history = []
    for epoch in range(1, epochs + 1):
        student.train()
        running, correct, total = 0.0, 0, 0
        for i, (x, y) in enumerate(train_loader):
            if max_train_batches is not None and i >= max_train_batches:
                break
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            s_logits = student(x)
            if teacher is None:
                loss = F.cross_entropy(s_logits, y)
            else:
                with torch.no_grad():
                    t_logits = teacher(x)
                loss = distillation_loss(s_logits, t_logits, y, T=T, alpha=alpha)
            loss.backward()
            optimizer.step()
            running += loss.item() * y.size(0)
            correct += (s_logits.argmax(1) == y).sum().item()
            total += y.size(0)
        train_loss = running / max(total, 1)
        train_acc = 100.0 * correct / max(total, 1)
        val_loss, val_acc = evaluate(student, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc})
        label = "with teacher" if teacher is not None else "no teacher"
        print(f"[{label}] Epoch {epoch}/{epochs} | train loss {train_loss:.4f} acc {train_acc:.2f}% | val loss {val_loss:.4f} acc {val_acc:.2f}%")
    return history
