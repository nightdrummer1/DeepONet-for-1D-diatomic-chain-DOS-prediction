import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import get_sample, DeepONetDataset
from torch.optim.lr_scheduler import StepLR


config = {
    "atom_num": 128,
    "bin_num": 100,
    "train_samples": 200,
    "val_samples": 50,
    "batch_size": 256,
    "epochs": 1000,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "basis_number": 80,
    "branch_hidden": [256, 512, 256],
    "trunk_hidden": [256, 512, 256],
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "save_model": True,
    "model_path": "best_deeponet_phonon.pth"
}


class DeepONet(nn.Module):
    def __init__(self, branch_input_dim, trunk_input_dim, basis_number,
                 branch_hidden, trunk_hidden):
        super().__init__()
        # Branch net
        layers_branch = []
        in_dim = branch_input_dim
        for h in branch_hidden:
            layers_branch.append(nn.Linear(in_dim, h))
            layers_branch.append(nn.ReLU())
            in_dim = h
        layers_branch.append(nn.Linear(in_dim, basis_number))
        self.branch = nn.Sequential(*layers_branch)

        # Trunk net
        layers_trunk = []
        in_dim = trunk_input_dim
        for h in trunk_hidden:
            layers_trunk.append(nn.Linear(in_dim, h))
            layers_trunk.append(nn.ReLU())
            in_dim = h
        layers_trunk.append(nn.Linear(in_dim, basis_number))
        self.trunk = nn.Sequential(*layers_trunk)

        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, u, y):
        b = self.branch(u)
        t = self.trunk(y)
        out = torch.sum(b * t, dim=1, keepdim=True) + self.bias
        return out



def train_model(model, train_loader, val_loader, config):
    device = config["device"]
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    decay = CosineAnnealingWarmRestarts(optimizer, T_0=100, T_mult=2, eta_min=1e-6)
    best_val_loss = float("inf")
    train_losses = []
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    train_losses, val_losses = [], []

    for epoch in range(config["epochs"]):
        model.train()
        total_train_loss = 0
        for u, omega, target in train_loader:
            u = u.to(device)
            omega = omega.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            pred = model(u, omega)
            loss = loss_fn(pred, target)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * u.size(0)

        avg_train_loss = total_train_loss / len(train_loader.dataset)
        decay.step()
        # 验证
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for u, omega, target in val_loader:
                u = u.to(device)
                omega = omega.to(device)
                target = target.to(device)
                pred = model(u, omega)
                loss = loss_fn(pred, target)
                total_val_loss += loss.item() * u.size(0)

        avg_val_loss = total_val_loss / len(val_loader.dataset)

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            if config["save_model"]:
                torch.save(model.state_dict(), config["model_path"])

        if (epoch+1) % 50 == 0:
            print(f"Epoch {epoch+1:3d}/{config['epochs']} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")

    print(f"Training finished. Best val loss: {best_val_loss:.6f}")
    # 加载最佳模型
    if config["save_model"]:
        model.load_state_dict(torch.load(config["model_path"]))
    return model, train_losses, val_losses



def visualize_prediction(model, test_raw, config, idx=0):
    """
    test_raw: list of (m, omega_centers, dos) for test configurations
    """
    device = config["device"]
    model.eval()

    m, omega_centers, dos_true = test_raw[idx]
    m_tensor = torch.tensor(m, dtype=torch.float32).to(device).unsqueeze(0)   # (1, N)
    dos_pred_list = []
    with torch.no_grad():
        for omega in omega_centers:
            omega_tensor = torch.tensor([[omega]], dtype=torch.float32).to(device)
            pred = model(m_tensor, omega_tensor)
            dos_pred_list.append(pred.item())

    dos_pred = np.array(dos_pred_list)

    plt.figure(figsize=(8,5))
    plt.plot(omega_centers, dos_true, 'b-', label='True DOS')
    plt.plot(omega_centers, dos_pred, 'r--', label='DeepONet Prediction')
    plt.xlabel('Frequency')
    plt.ylabel('DOS')
    plt.title(f'Phonon DOS Prediction (Test Config {idx})')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'result_picture/{idx}.png')
    plt.show()

    # 计算相对 L2 误差
    l2_error = np.linalg.norm(dos_true - dos_pred) / (np.linalg.norm(dos_true) + 1e-8)
    print(f"Relative L2 error: {l2_error:.4%}")



if __name__ == "__main__":
    # 生成原始数据（构型级）
    print("Generating training data...")
    train_raw = get_sample(config["train_samples"], config["atom_num"], config["bin_num"])
    val_raw = get_sample(config["val_samples"], config["atom_num"], config["bin_num"])
    test_raw = get_sample(10, config["atom_num"], config["bin_num"])   # 10 个测试构型

    # 转化为 DeepONet 数据集
    train_dataset = DeepONetDataset(train_raw)
    val_dataset = DeepONetDataset(val_raw)

    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False)

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    # 模型实例化
    model = DeepONet(
        branch_input_dim=config["atom_num"],
        trunk_input_dim=1,
        basis_number=config["basis_number"],
        branch_hidden=config["branch_hidden"],
        trunk_hidden=config["trunk_hidden"]
    )

    # 训练
    model, train_losses, val_losses = train_model(model, train_loader, val_loader, config)

    # 绘制损失曲线
    plt.figure()
    plt.semilogy(train_losses, label='Train Loss')
    plt.semilogy(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.grid(True)
    plt.title('Training History')
    plt.savefig('result_picture/train_history.png')
    plt.show()

    # 测试：随机选几个测试构型可视化
    for i in range(min(3, len(test_raw))):
        visualize_prediction(model, test_raw, config, idx=i)
