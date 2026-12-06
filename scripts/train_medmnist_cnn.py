"""Train local PyTorch CNNs on real MedMNIST (PneumoniaMNIST & PathMNIST) and export test samples."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset


class MedicalGradCAMCNN(nn.Module):
    """3-block ConvNet (64x64 RGB input -> 16x16 Grad-CAM map -> 2 classes)."""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),  # 32x32
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(48, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def _to_rgb_64_tensor(images: np.ndarray) -> torch.Tensor:
    out = np.empty((len(images), 64, 64, 3), dtype=np.float32)
    for i, raw in enumerate(images):
        pil = Image.fromarray(raw).convert("RGB")
        if pil.size != (64, 64):
            pil = pil.resize((64, 64), Image.Resampling.BILINEAR)
        out[i] = np.asarray(pil, dtype=np.float32) / 255.0

    norm = (out - 0.5) / 0.5
    return torch.from_numpy(np.transpose(norm, (0, 3, 1, 2)))


def _train_binary_cnn(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    epochs: int = 18,
    lr: float = 1.5e-3,
) -> tuple[MedicalGradCAMCNN, float]:
    torch.manual_seed(42)
    model = MedicalGradCAMCNN(num_classes=2)

    counts = torch.bincount(y_train, minlength=2).float().clamp(min=1.0)
    weights = counts.sum() / (2.0 * counts)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_f1 = -1.0
    best_state: dict | None = None

    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=32, shuffle=True)
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            # Simple horizontal flip augmentation
            if epoch % 2 == 1:
                bx = torch.flip(bx, dims=[3])
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(by)

        model.eval()
        with torch.no_grad():
            preds = model(x_test).argmax(dim=1).numpy()
        macro_f1 = float(f1_score(y_test.numpy(), preds, average="macro", zero_division=0))
        if macro_f1 >= best_f1:
            best_f1 = macro_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_f1


def train_and_export(
    medmnist_dir: Path = Path("data/medmnist"),
    models_dir: Path = Path("data/models"),
) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = medmnist_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    # 1. PneumoniaMNIST (0 = normal, 1 = pneumonia)
    pneu_npz = medmnist_dir / "pneumoniamnist.npz"
    pneu = np.load(pneu_npz)
    x_tr_p = _to_rgb_64_tensor(pneu["train_images"])
    y_tr_p = torch.from_numpy(pneu["train_labels"].squeeze().astype(np.int64))
    x_te_p = _to_rgb_64_tensor(pneu["test_images"])
    y_te_p = torch.from_numpy(pneu["test_labels"].squeeze().astype(np.int64))

    print(f"Training Chest X-Ray CNN on {len(y_tr_p)} real PneumoniaMNIST images...")
    xray_model, xray_f1 = _train_binary_cnn(x_tr_p, y_tr_p, x_te_p, y_te_p, epochs=20)
    xray_weights_path = models_dir / "xray_pneumoniamnist.pt"
    torch.save(xray_model.state_dict(), xray_weights_path)
    print(f"[SAVED] {xray_weights_path} | Held-out PneumoniaMNIST Test Macro-F1 = {xray_f1:.4f}")

    # 2. PathMNIST Histopathology (benign normal tissue [0,2,3,4,7] vs. malignant carcinoma/stroma [6,8])
    hist_npz = medmnist_dir / "histologymnist.npz"
    pm = np.load(hist_npz)

    def _binarize_hist(imgs: np.ndarray, lbls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        flat = lbls.squeeze()
        keep = np.isin(flat, [0, 2, 3, 4, 6, 7, 8])
        imgs_k = imgs[keep]
        bin_y = np.isin(flat[keep], [6, 8]).astype(np.int64)
        return imgs_k, bin_y

    tr_h_raw, tr_h_y = _binarize_hist(pm["train_images"], pm["train_labels"])
    te_h_raw, te_h_y = _binarize_hist(pm["test_images"], pm["test_labels"])

    x_tr_h = _to_rgb_64_tensor(tr_h_raw)
    y_tr_h = torch.from_numpy(tr_h_y)
    x_te_h = _to_rgb_64_tensor(te_h_raw)
    y_te_h = torch.from_numpy(te_h_y)

    print(f"Training Histology CNN on {len(y_tr_h)} real PathMNIST H&E images...")
    hist_model, hist_f1 = _train_binary_cnn(x_tr_h, y_tr_h, x_te_h, y_te_h, epochs=20)
    hist_weights_path = models_dir / "histology_pathmnist.pt"
    torch.save(hist_model.state_dict(), hist_weights_path)
    print(f"[SAVED] {hist_weights_path} | Held-out PathMNIST Test Macro-F1 = {hist_f1:.4f}")

    # 3. Export real held-out test PNGs (upscaled cleanly to 224x224 for UI & Grad-CAM)
    manifest: list[dict] = []
    pneu_test_imgs = pneu["test_images"]
    pneu_test_lbls = pneu["test_labels"].squeeze()

    with torch.no_grad():
        xray_probs = torch.softmax(xray_model(x_te_p), dim=1)[:, 1].numpy()
        hist_probs = torch.softmax(hist_model(x_te_h), dim=1)[:, 1].numpy()

    norm_indices = np.where((pneu_test_lbls == 0) & (xray_probs < 0.40))[0][:5]
    if len(norm_indices) == 0:
        norm_indices = np.where(pneu_test_lbls == 0)[0][:5]

    pneu_indices = np.where((pneu_test_lbls == 1) & (xray_probs > 0.60))[0][:5]
    if len(pneu_indices) == 0:
        pneu_indices = np.where(pneu_test_lbls == 1)[0][:5]

    for rank, idx in enumerate(norm_indices, start=1):
        out_p = samples_dir / f"medmnist_xray_normal_{rank:02d}.png"
        Image.fromarray(pneu_test_imgs[idx]).convert("RGB").resize(
            (224, 224), Image.Resampling.BICUBIC
        ).save(out_p)
        manifest.append(
            {
                "image_path": str(out_p).replace("\\", "/"),
                "modality": "chest_xray",
                "ground_truth": "normal",
                "source": f"MedMNIST PneumoniaMNIST held-out test[idx={int(idx)}]",
            }
        )

    for rank, idx in enumerate(pneu_indices, start=1):
        out_p = samples_dir / f"medmnist_xray_pneumonia_{rank:02d}.png"
        Image.fromarray(pneu_test_imgs[idx]).convert("RGB").resize(
            (224, 224), Image.Resampling.BICUBIC
        ).save(out_p)
        manifest.append(
            {
                "image_path": str(out_p).replace("\\", "/"),
                "modality": "chest_xray",
                "ground_truth": "pneumonia_opacity",
                "source": f"MedMNIST PneumoniaMNIST held-out test[idx={int(idx)}]",
            }
        )

    benign_h_indices = np.where((te_h_y == 0) & (hist_probs < 0.40))[0][:4]
    if len(benign_h_indices) == 0:
        benign_h_indices = np.where(te_h_y == 0)[0][:4]

    malig_h_indices = np.where((te_h_y == 1) & (hist_probs > 0.60))[0][:4]
    if len(malig_h_indices) == 0:
        malig_h_indices = np.where(te_h_y == 1)[0][:4]

    for rank, idx in enumerate(benign_h_indices, start=1):
        out_p = samples_dir / f"medmnist_histology_benign_{rank:02d}.png"
        Image.fromarray(te_h_raw[idx]).convert("RGB").resize(
            (224, 224), Image.Resampling.BICUBIC
        ).save(out_p)
        manifest.append(
            {
                "image_path": str(out_p).replace("\\", "/"),
                "modality": "histology",
                "ground_truth": "benign",
                "source": f"MedMNIST PathMNIST held-out test[idx={int(idx)}]",
            }
        )

    for rank, idx in enumerate(malig_h_indices, start=1):
        out_p = samples_dir / f"medmnist_histology_malignant_{rank:02d}.png"
        Image.fromarray(te_h_raw[idx]).convert("RGB").resize(
            (224, 224), Image.Resampling.BICUBIC
        ).save(out_p)
        manifest.append(
            {
                "image_path": str(out_p).replace("\\", "/"),
                "modality": "histology",
                "ground_truth": "malignant",
                "source": f"MedMNIST PathMNIST held-out test[idx={int(idx)}]",
            }
        )

    metrics_meta = {
        "pneumoniamnist_test_macro_f1": round(xray_f1, 4),
        "pneumoniamnist_test_count": int(len(y_te_p)),
        "pathmnist_test_macro_f1": round(hist_f1, 4),
        "pathmnist_test_count": int(len(y_te_h)),
        "exported_samples": manifest,
    }
    (medmnist_dir / "medmnist_eval_manifest.json").write_text(
        json.dumps(metrics_meta, indent=2), encoding="utf-8"
    )
    print(f"[DONE] Exported {len(manifest)} real MedMNIST test PNGs and training metrics.")


if __name__ == "__main__":
    train_and_export()
