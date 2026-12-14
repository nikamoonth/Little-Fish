
import os
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models


# ==========================================
# 1. Configuration
# ==========================================

SEED = 42
BATCH_SIZE = 64
#EPOCHS = 100
EPOCHS = 10
LEARNING_RATE = 0.1
WEIGHT_DECAY = 5e-4
NUM_CLASSES = 10

DATA_DIR = "./DataSet"
CHECKPOINT_DIR = "./checkpoints"
RESULTS_DIR = "./results"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# 2. Reproducibility
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==========================================
# 3. Data preprocessing
# ==========================================

mean = (0.4914, 0.4822, 0.4465)
std = (0.2470, 0.2435, 0.2616)

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])


# ==========================================
# 4. Load CIFAR-10
# ==========================================

train_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=False,
    transform=train_transform
)

# Separate dataset instance for validation:
# no random augmentation is applied.
val_dataset_full = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=False,
    transform=test_transform
)

train_size = 45000
val_size = 5000

generator = torch.Generator().manual_seed(SEED)

train_subset, val_subset_indices = random_split(
    range(len(train_dataset)),
    [train_size, val_size],
    generator=generator
)
print("up to here")
# Use the same indices for both dataset instances.
from torch.utils.data import Subset

train_subset = Subset(train_dataset, train_subset.indices)
val_subset = Subset(
    val_dataset_full,
    val_subset_indices.indices
)

test_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=test_transform
)

train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

class_names = train_dataset.classes

print("Classes:", class_names)
print("Training samples:", len(train_subset))
print("Validation samples:", len(val_subset))
print("Test samples:", len(test_dataset))


# ==========================================
# 5. Initialize ResNet-18
# ==========================================

model = models.resnet18(weights=None)

# Adapt the first convolution for CIFAR-10.
model.conv1 = nn.Conv2d(
    3, 64,
    kernel_size=3,
    stride=1,
    padding=1,
    bias=False
)

# Remove initial max pooling.
model.maxpool = nn.Identity()

# Replace the classification layer.
model.fc = nn.Linear(
    model.fc.in_features,
    NUM_CLASSES
)

model = model.to(device)


# ==========================================
# 6. Loss, optimizer and scheduler
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.SGD(
    model.parameters(),
    lr=LEARNING_RATE,
    momentum=0.9,
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS
)


# ==========================================
# 7. Training function
# ==========================================

def train_one_epoch(model, loader):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = 100 * correct / total

    return avg_loss, accuracy


# ==========================================
# 8. Evaluation function
# ==========================================

def evaluate(model, loader):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = 100 * correct / total

    return avg_loss, accuracy


# ==========================================
# 9. Training loop
# ==========================================

best_val_accuracy = 0
history = []

for epoch in range(EPOCHS):

    train_loss, train_acc = train_one_epoch(
        model, train_loader
    )

    val_loss, val_acc = evaluate(
        model, val_loader
    )

    current_lr = optimizer.param_groups[0]["lr"]

    scheduler.step()

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "val_loss": val_loss,
        "val_accuracy": val_acc,
        "learning_rate": current_lr
    })

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_acc:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_acc:.2f}%"
    )

    if val_acc > best_val_accuracy:

        best_val_accuracy = val_acc

        torch.save(
            model.state_dict(),
            os.path.join(
                CHECKPOINT_DIR,
                "best_model.pt"
            )
        )

# Save final model.
torch.save(
    model.state_dict(),
    os.path.join(
        CHECKPOINT_DIR,
        "final_model.pt"
    )
)

# Save training history.
pd.DataFrame(history).to_csv(
    os.path.join(RESULTS_DIR, "history.csv"),
    index=False
)

# Save configuration and class mapping.
config = {
    "architecture": "ResNet18",
    "dataset": "CIFAR10",
    "num_classes": NUM_CLASSES,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "momentum": 0.9,
    "seed": SEED,
    "class_names": class_names
}

with open(
    os.path.join(RESULTS_DIR, "config.json"), "w"
) as f:
    json.dump(config, f, indent=4)


# ==========================================
# 10. Final test evaluation
# ==========================================

model.load_state_dict(
    torch.load(
        os.path.join(CHECKPOINT_DIR, "best_model.pt"),
        map_location=device,
        weights_only=True
    )
)

test_loss, test_accuracy = evaluate(
    model, test_loader
)

print("\nFinal test results:")
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.2f}%")
