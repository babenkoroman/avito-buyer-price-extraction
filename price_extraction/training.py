"""Общее для обучения обоих подходов: точность вычислений и цикл с выбором лучшей эпохи."""

import os
import time

import torch
from transformers import get_linear_schedule_with_warmup, set_seed

from .metrics import apply_thresholds, macro_f1, tune_thresholds

SEED = 3

# детерминированным cuBLAS нужен фиксированный workspace; переменная читается при первом
# обращении к cuBLAS, поэтому задаём её при импорте пакета, до любой работы с видеокартой
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


# доля видеопамяти для PyTorch. С лимитом PyTorch чистит кэш.
GPU_MEMORY_FRACTION = 0.8


def limit_gpu_memory(fraction: float = GPU_MEMORY_FRACTION) -> None:
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(fraction)


def seed_everything(seed: int = SEED) -> None:
    """Сиды Python/NumPy/torch, детерминированные CUDA-ядра и лимит видеопамяти.

    Вызывается в load_qa/load_encoder (голова классификатора инициализируется случайно
    при from_pretrained) и в начале каждого обучения.
    """
    limit_gpu_memory()
    set_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


# DeBERTa в transformers падает в bf16/fp16: маска внимания заполняется числом вне их диапазона
FP32_MODEL_TYPES = {"deberta", "deberta-v2"}


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def amp_dtype(model=None):
    """bf16, если видеокарта умеет (RTX 30xx/40xx), иначе fp16; None - без смешанной точности."""
    if not torch.cuda.is_available():
        return None
    if model is not None and model.config.model_type in FP32_MODEL_TYPES:
        torch.backends.cuda.matmul.allow_tf32 = True   # fp32, но матричные умножения на тензорных ядрах
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocast(dtype):
    return torch.autocast(device_type=device(), dtype=dtype or torch.float32, enabled=dtype is not None)


def cal_f1(entries, frame) -> float:
    """macro-F1 на отложенной части с порогами, подобранными на ней же: для выбора эпохи."""
    thresholds = tune_thresholds(entries, list(frame["target"]))
    return macro_f1(frame, apply_thresholds(entries, thresholds))[1]


def train_loop(model, epoch_batches, compute_loss, steps, evaluate=None,
               epochs=3, lr=5e-5, weight_decay=0.01, warmup=0.1, verbose=True) -> list:
    """AdamW с линейным прогревом, клиппинг градиента, смешанная точность.

    epoch_batches() - батчи одной эпохи; compute_loss(batch) - loss батча;
    evaluate() - macro-F1 после эпохи. В конце в модель загружаются веса лучшей эпохи.
    Возвращает историю F1 по эпохам.
    """
    dtype = amp_dtype(model)
    total = epochs * steps
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = get_linear_schedule_with_warmup(opt, int(warmup * total), total)
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)  # bf16 масштабирования не требует

    best_f1, best_state, history = -1.0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        running, started = 0.0, time.time()
        for batch in epoch_batches():
            loss = compute_loss(batch)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()

        line = f"epoch {epoch}: loss {running / steps:.4f}"
        if evaluate is not None:
            f1 = evaluate()
            history.append(f1)
            line += f", macro-F1 на eval {f1:.4f}"
            if f1 > best_f1:
                best_f1 = f1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"{line}, {(time.time() - started) / 60:.1f} мин")

    if best_state is not None:
        model.load_state_dict(best_state)
    return history
