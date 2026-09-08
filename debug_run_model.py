import os
import torch
import h5py
from models.model import TFNet
from utils.train_utils import train_loop, eval_loop  # if available
import numpy as np

# ======================================================
# 1. Device
# ======================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Usando device:", device)

# ======================================================
# 2. Reduced dataset for debug
# ======================================================
data_path = "data/rbc_data"  # replace with the correct path
with h5py.File(data_path, "r") as f:
    # select only a few entries for debugging
    x_train = np.array(f["x_train"][:4])   # first 4 samples
    y_train = np.array(f["y_train"][:4])
    x_val   = np.array(f["x_val"][:2])
    y_val   = np.array(f["y_val"][:2])

# Convert to torch tensor
x_train = torch.tensor(x_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
x_val = torch.tensor(x_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.float32)

train_data = list(zip(x_train, y_train))
val_data = list(zip(x_val, y_val))

# ======================================================
# 3. Initialize model
# ======================================================
# here use the same parameters as run_model.py
model = TFNet(
    input_channels=x_train.shape[1],
    output_channels=y_train.shape[2],
    kernel_size=3,
    dropout_rate=0.0,
    time_range=y_train.shape[1],
    h_dim=x_train.shape[2],
    w_dim=x_train.shape[3],
    inp_dim=y_train.shape[2]
).to(device)

# ======================================================
# 4. Optimizer and loss
# ======================================================
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = torch.nn.MSELoss()

# ======================================================
# 5. Reduced training loop
# ======================================================
def train_one_epoch(model, optimizer, criterion, data):
    model.train()
    total_loss = 0
    for xx, yy in data:
        xx, yy = xx.to(device), yy.to(device)
        optimizer.zero_grad()

        B, T, D, H, W = yy.shape
        x_cur = xx.clone()
        loss_acc = 0
        for t in range(T):
            y_t = yy[:, t]
            y_pred = model(x_cur)
            loss_acc += criterion(y_pred, y_t)
            # autoregression
            x_cur = torch.cat([x_cur[:, D:], y_pred], dim=1)

        loss_acc.backward()
        optimizer.step()
        total_loss += loss_acc.item()
    return total_loss / len(data)

# ======================================================
# 6. Run 1 epoch as a test
# ======================================================
loss = train_one_epoch(model, optimizer, criterion, train_data)
print("Loss su mini batch:", loss)

# ======================================================
# 7. Quick validation test
# ======================================================
model.eval()
with torch.no_grad():
    val_loss = 0
    for xx, yy in val_data:
        xx, yy = xx.to(device), yy.to(device)
        B, T, D, H, W = yy.shape
        x_cur = xx.clone()
        loss_acc = 0
        for t in range(T):
            y_t = yy[:, t]
            y_pred = model(x_cur)
            loss_acc += criterion(y_pred, y_t)
            x_cur = torch.cat([x_cur[:, D:], y_pred], dim=1)
        val_loss += loss_acc.item()
    val_loss /= len(val_data)
print("Validation loss mini batch:", val_loss)
