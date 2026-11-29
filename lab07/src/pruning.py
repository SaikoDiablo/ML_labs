import copy
from typing import Dict, List, Tuple

import torch
import torch.nn as nn


PRUNABLE_TYPES = (nn.Conv2d, nn.Linear)


def get_prunable_params(model: nn.Module) -> List[Tuple[str, nn.Parameter]]:
    params = []
    for name, module in model.named_modules():
        if isinstance(module, PRUNABLE_TYPES):
            params.append((f"{name}.weight", module.weight))
    return params


def apply_mask(param: torch.Tensor, mask: torch.Tensor):
    param.data.mul_(mask)


def make_global_mask(model: nn.Module, sparsity: float) -> Dict[str, torch.Tensor]:
    """Mask smallest |weights| globally across all prunable layers."""
    prunable = get_prunable_params(model)
    if not prunable or sparsity <= 0:
        return {name: torch.ones_like(p, dtype=torch.bool) for name, p in prunable}
    all_weights = torch.cat([p.detach().abs().flatten().cpu() for _, p in prunable])
    k = int(sparsity * all_weights.numel())
    if k <= 0:
        thresh = -1.0
    else:
        k = min(k, all_weights.numel())
        thresh = torch.kthvalue(all_weights, k).values.item()
    masks = {}
    for name, p in prunable:
        masks[name] = (p.detach().abs() > thresh).to(p.device)
    return masks


def make_layerwise_mask(model: nn.Module, sparsity: float) -> Dict[str, torch.Tensor]:
    """Mask smallest |weights| independently per prunable layer."""
    masks = {}
    for name, p in get_prunable_params(model):
        if sparsity <= 0:
            masks[name] = torch.ones_like(p, dtype=torch.bool)
            continue
        flat = p.detach().abs().flatten().cpu()
        k = int(sparsity * flat.numel())
        if k <= 0:
            thresh = -1.0
        else:
            k = min(k, flat.numel())
            thresh = torch.kthvalue(flat, k).values.item()
        masks[name] = (p.detach().abs() > thresh).to(p.device)
    return masks


def apply_masks(model: nn.Module, masks: Dict[str, torch.Tensor]):
    for name, module in model.named_modules():
        if isinstance(module, PRUNABLE_TYPES):
            key = f"{name}.weight"
            if key in masks:
                apply_mask(module.weight, masks[key])


def current_sparsity(model: nn.Module) -> float:
    total, zeros = 0, 0
    for _, module in model.named_modules():
        if isinstance(module, PRUNABLE_TYPES):
            w = module.weight.data
            total += w.numel()
            zeros += (w == 0).sum().item()
    return (zeros / total) if total else 0.0


def fine_tune_with_mask(model, masks, train_loader, val_loader, device, epochs=3, lr=1e-3, max_train_batches=None):
    import torch.nn as nn
    from utils import evaluate

    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # ensure mask applied before training
    apply_masks(model, masks)
    for epoch in range(1, epochs + 1):
        model.train()
        running, correct, total = 0.0, 0, 0
        for i, (x, y) in enumerate(train_loader):
            if max_train_batches is not None and i >= max_train_batches:
                break
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            apply_masks(model, masks)  # keep mask fixed
            running += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
        val_loss, val_acc = evaluate(model, val_loader, device)
        print(f"  finetune {epoch}/{epochs} | train acc {100.0*correct/max(total,1):.2f}% | val acc {val_acc:.2f}%")
    return model


def structured_prune_filters(model: nn.Module, prune_fraction: float) -> nn.Module:
    """Remove whole conv filters by L2 norm at given fraction. Returns a new smaller model when possible.
    For simplicity and to keep architecture consistent for comparison, we zero-out entire filters (structured sparsity)
    rather than physically removing channels (which would require rebuilding downstream layers). This yields real
    structured zeros; dense kernels may still not speed up, but it represents filter removal.
    """
    m = copy.deepcopy(model)
    for name, module in m.named_modules():
        if isinstance(module, nn.Conv2d):
            w = module.weight.data  # [out, in, k, k]
            norms = w.view(w.size(0), -1).norm(p=2, dim=1)
            n_prune = int(prune_fraction * w.size(0))
            if n_prune <= 0:
                continue
            prune_idx = torch.argsort(norms)[:n_prune]
            w[prune_idx] = 0.0
            if module.bias is not None:
                module.bias.data[prune_idx] = 0.0
    return m


def dense_state_dict_bytes(model: nn.Module) -> bytes:
    import io
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getvalue()


def sparse_state_dict_bytes(model: nn.Module) -> bytes:
    """Save weights in a sparse-friendly representation (COO for pruned tensors) to compare on-disk size."""
    import io
    sd = model.state_dict()
    sparse_sd = {}
    for k, v in sd.items():
        if torch.is_tensor(v) and v.is_floating_point() and (v == 0).any():
            sparse_sd[k] = {"__sparse__": True, "tensor": v.to_sparse_coo()}
        else:
            sparse_sd[k] = v
    buf = io.BytesIO()
    torch.save(sparse_sd, buf)
    return buf.getvalue()
