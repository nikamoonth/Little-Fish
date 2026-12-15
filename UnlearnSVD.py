
import os
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models


# ============================================================
# 1. Configuration
# ============================================================

# DATA_DIR must be the parent directory containing:
# cifar-10-batches-py/
DATA_DIR = "./DataSet"

# Directory containing best_model.pt
CHECKPOINT_DIR = "./checkpoints"

CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pt")

DEVICE = torch.device("cpu")

# Experiment configuration
FORGET_CLASS = 3       # Cat in CIFAR-10
SAMPLES_PER_CLASS = 100
FORGET_SAMPLES = 900

BATCH_SIZE = 8
RANDOM_SEED = 42


# ============================================================
# 2. Reproducibility
# ============================================================

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ============================================================
# 3. Dataset preprocessing
# ============================================================

# CIFAR-10 normalization values
mean = (0.4914, 0.4822, 0.4465)
std = (0.2470, 0.2435, 0.2616)

# No random augmentation: we want consistent activations
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])


# ============================================================
# 4. Load CIFAR-10
# ============================================================

# Load the existing Python batch files.
# download=False prevents downloading the dataset again.

train_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=False,
    transform=transform
)

test_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=False,
    download=False,
    transform=transform
)

# Extract labels from the dataset's targets attribute
targets = np.array(train_dataset.targets)

print("Training dataset size:", len(train_dataset))
print("Test dataset size:", len(test_dataset))
print("Targets shape:", targets.shape)
print("Available classes:", np.unique(targets))


# ============================================================
# 5. Load the trained ResNet-18
# ============================================================

model = models.resnet18(weights=None)

# Same CIFAR-10 architecture used during training
model.conv1 = nn.Conv2d(
    3, 64,
    kernel_size=3,
    stride=1,
    padding=1,
    bias=False
)

model.maxpool = nn.Identity()
model.fc = nn.Linear(model.fc.in_features, 10)

# Load the trained weights
model.load_state_dict(
    torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )
)

model = model.to(DEVICE)
model.eval()

print("Trained ResNet-18 loaded successfully.")


# ============================================================
# 6. Select retain and forget samples
# ============================================================

# Indices of all samples belonging to the forget class
forget_indices = np.where(targets == FORGET_CLASS)[0]

# Select the required number of forget samples
rng = np.random.default_rng(RANDOM_SEED)

forget_indices = rng.choice(
    forget_indices,
    size=FORGET_SAMPLES,
    replace=False
)

# Select retain samples:
# 100 samples from each of the other nine classes
retain_indices = np.concatenate([
    rng.choice(
        np.where(targets == class_id)[0],
        size=SAMPLES_PER_CLASS,
        replace=False
    )
    for class_id in range(10)
    if class_id != FORGET_CLASS
])

# Create dataset subsets
forget_dataset = Subset(
    train_dataset,
    forget_indices.tolist()
)

retain_dataset = Subset(
    train_dataset,
    retain_indices.tolist()
)

print("\nSample selection:")
print("Forget samples:", len(forget_dataset))
print("Retain samples:", len(retain_dataset))


# ============================================================
# 7. Verify class distributions
# ============================================================

print("\nForget class distribution:")
print(np.unique(targets[forget_indices], return_counts=True))

print("\nRetain class distribution:")
print(np.unique(targets[retain_indices], return_counts=True))


# ============================================================
# 8. Create data loaders
# ============================================================

retain_loader = DataLoader(
    retain_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

forget_loader = DataLoader(
    forget_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nData loaders created:")
print("Retain batches:", len(retain_loader))
print("Forget batches:", len(forget_loader))


# ============================================================
# 9. Collect layerwise activation covariance matrices
# ============================================================

import torch.nn.functional as F


def collect_layer_covariances(model, loader, device):
    """
    Collect input-activation covariance matrices for every
    convolutional and fully connected layer.

    For Conv2d:
        Convert input feature maps into local patches using unfold.

    For Linear:
        Treat each input feature vector as one observation.

    Returns:
        Dictionary containing one covariance matrix per layer.
    """

    statistics = {}
    hooks = []

    # Register hooks on all Conv2d and Linear layers
    for name, module in model.named_modules():

        if isinstance(module, (nn.Conv2d, nn.Linear)):
            statistics[name] = {
                "covariance": None,
                "observations": 0
            }

            def hook_fn(module, inputs, layer_name=name):

                x = inputs[0].detach().cpu()

                if isinstance(module, nn.Conv2d):

                    # Convert feature maps into local patches
                    patches = F.unfold(
                        x,
                        kernel_size=module.kernel_size,
                        dilation=module.dilation,
                        padding=module.padding,
                        stride=module.stride
                    )

                    # Shape: (batch * number_of_patches, features)
                    rows = patches.transpose(1, 2).reshape(
                        -1, patches.shape[1]
                    )

                else:
                    # Each input vector is one observation
                    rows = x.reshape(-1, x.shape[-1])

                # Accumulate covariance in float64
                rows = rows.to(torch.float64)

                covariance = rows.T @ rows

                if statistics[layer_name]["covariance"] is None:
                    statistics[layer_name]["covariance"] = covariance
                else:
                    statistics[layer_name]["covariance"] += covariance

                statistics[layer_name]["observations"] += rows.shape[0]

            hooks.append(module.register_forward_pre_hook(hook_fn))

    # Forward pass: collect activations without updating weights
    model.eval()

    with torch.inference_mode():
        for images, _ in loader:
            images = images.to(device)
            model(images)

    # Remove hooks after collection
    for hook in hooks:
        hook.remove()

    return statistics


# ============================================================
# 10. Collect retain and forget representations
# ============================================================

print("\nCollecting retain activations...")

retain_statistics = collect_layer_covariances(
    model,
    retain_loader,
    DEVICE
)

print("Collecting forget activations...")

forget_statistics = collect_layer_covariances(
    model,
    forget_loader,
    DEVICE
)


# ============================================================
# 11. Inspect collected representations
# ============================================================

print("\nLayerwise activation information:")

for layer_name in retain_statistics:

    retain_info = retain_statistics[layer_name]
    forget_info = forget_statistics[layer_name]

    print(f"\nLayer: {layer_name}")
    print("Retain covariance shape:",
          retain_info["covariance"].shape)
    print("Forget covariance shape:",
          forget_info["covariance"].shape)
    print("Retain observations:",
          retain_info["observations"])
    print("Forget observations:",
          forget_info["observations"])


# ============================================================
# 12. Calculate SVD-equivalent information
# ============================================================

def calculate_svd_statistics(statistics):
    """
    Calculate feature-space singular directions and
    normalized squared singular values from covariance matrices.

    C = A.T @ A
    C = V @ diag(lambda) @ V.T

    lambda contains squared singular values.
    """

    svd_results = {}

    for layer_name, info in statistics.items():

        covariance = info["covariance"]

        # Ensure numerical symmetry
        covariance = (covariance + covariance.T) / 2

        # Symmetric eigendecomposition
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)

        # Sort eigenvalues in descending order
        indices = torch.argsort(eigenvalues, descending=True)

        eigenvalues = eigenvalues[indices]
        eigenvectors = eigenvectors[:, indices]

        # Remove tiny negative values from numerical errors
        eigenvalues = torch.clamp(eigenvalues, min=0)

        # Normalize squared singular values
        total = eigenvalues.sum()

        if total > 0:
            importance = eigenvalues / total
        else:
            importance = torch.zeros_like(eigenvalues)

        svd_results[layer_name] = {
            "directions": eigenvectors,
            "eigenvalues": eigenvalues,
            "importance": importance
        }

    return svd_results


# ============================================================
# 13. Calculate retain and forget SVD statistics
# ============================================================

print("\nCalculating retain SVD statistics...")

retain_svd = calculate_svd_statistics(
    retain_statistics
)

print("Calculating forget SVD statistics...")

forget_svd = calculate_svd_statistics(
    forget_statistics
)


# ============================================================
# 14. Inspect SVD results
# ============================================================

for layer_name in ["conv1", "layer1.0.conv1", "fc"]:

    print(f"\nLayer: {layer_name}")

    print("Retain directions:",
          retain_svd[layer_name]["directions"].shape)

    print("Forget directions:",
          forget_svd[layer_name]["directions"].shape)

    print("First 10 retain eigenvalues:")
    print(retain_svd[layer_name]["eigenvalues"][:10])

    print("First 10 forget eigenvalues:")
    print(forget_svd[layer_name]["eigenvalues"][:10])

    print("First 10 retain importance values:")
    print(retain_svd[layer_name]["importance"][:10])

    print("First 10 forget importance values:")
    print(forget_svd[layer_name]["importance"][:10])




# ============================================================
# 15. CONV1: IMPORTANCE WEIGHTS
# ============================================================

import copy

ALPHA_RETAIN = 100
ALPHA_FORGET = 3

def calculate_importance_weights(p, alpha):
    return (alpha * p) / ((alpha - 1) * p + 1)


retain_p = retain_svd["conv1"]["importance"]
forget_p = forget_svd["conv1"]["importance"]

retain_weights = calculate_importance_weights(
    retain_p, ALPHA_RETAIN
)

forget_weights = calculate_importance_weights(
    forget_p, ALPHA_FORGET
)


# ============================================================
# 16. CONSTRUCT IMPORTANCE MATRICES
# ============================================================

V_r = retain_svd["conv1"]["directions"]
V_f = forget_svd["conv1"]["directions"]

M_r = (V_r * retain_weights.unsqueeze(0)) @ V_r.T
M_f = (V_f * forget_weights.unsqueeze(0)) @ V_f.T


# ============================================================
# 17. CONSTRUCT FORGETTING PROJECTION
# ============================================================

I = torch.eye(M_f.shape[0], dtype=M_f.dtype)

P = I - M_f + M_f @ M_r

print("Projection shape:", P.shape)
print("Projection finite:", torch.isfinite(P).all().item())


# ============================================================
# 18. PRESERVE ORIGINAL MODEL AND CREATE COPY
# ============================================================

# Keep the original trained model unchanged
original_model = copy.deepcopy(model)

# This copy will receive the unlearning transformation
unlearned_model = copy.deepcopy(model)


# ============================================================
# 19. MODIFY CONV1 WEIGHTS
# ============================================================

# Original convolution weights:
# (out_channels, in_channels, kernel_height, kernel_width)

original_weight = unlearned_model.conv1.weight.data

out_channels = original_weight.shape[0]

# Flatten each output filter:
# (64, 3, 3, 3) -> (64, 27)

W = original_weight.reshape(out_channels, -1)

# Convert projection to the model's dtype
P = P.to(dtype=W.dtype, device=W.device)

# Apply the input-side projection
W_new = W @ P.T

# Restore original convolution weight dimensions
unlearned_model.conv1.weight.data.copy_(
    W_new.reshape_as(original_weight)
)

unlearned_model.eval()

print("conv1 weights modified successfully.")


# ============================================================
# 20. PREPARE TEST RETAIN AND FORGET SUBSETS
# ============================================================

test_targets = np.array(test_dataset.targets)

test_forget_indices = np.where(
    test_targets == FORGET_CLASS
)[0]

test_retain_indices = np.where(
    test_targets != FORGET_CLASS
)[0]

test_forget_dataset = Subset(
    test_dataset,
    test_forget_indices.tolist()
)

test_retain_dataset = Subset(
    test_dataset,
    test_retain_indices.tolist()
)

test_forget_loader = DataLoader(
    test_forget_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_retain_loader = DataLoader(
    test_retain_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# 21. EVALUATION FUNCTION
# ============================================================

def evaluate_accuracy(model, loader, device):

    model.eval()

    correct = 0
    total = 0

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100 * correct / total


# ============================================================
# 22. EVALUATE ORIGINAL MODEL
# ============================================================

original_retain_accuracy = evaluate_accuracy(
    original_model,
    test_retain_loader,
    DEVICE
)

original_forget_accuracy = evaluate_accuracy(
    original_model,
    test_forget_loader,
    DEVICE
)


# ============================================================
# 23. EVALUATE UNLEARNED MODEL
# ============================================================

unlearned_retain_accuracy = evaluate_accuracy(
    unlearned_model,
    test_retain_loader,
    DEVICE
)

unlearned_forget_accuracy = evaluate_accuracy(
    unlearned_model,
    test_forget_loader,
    DEVICE
)


# ============================================================
# 24. DISPLAY RESULTS
# ============================================================

print("\n========== UNLEARNING RESULTS ==========")

print("\nOriginal model:")
print(f"Retain accuracy: {original_retain_accuracy:.2f}%")
print(f"Forget accuracy: {original_forget_accuracy:.2f}%")

print("\nModified model (conv1 only):")
print(f"Retain accuracy: {unlearned_retain_accuracy:.2f}%")
print(f"Forget accuracy: {unlearned_forget_accuracy:.2f}%")

print("\nChanges:")
print(
    f"Retain accuracy change: "
    f"{unlearned_retain_accuracy - original_retain_accuracy:+.2f} percentage points"
)

print(
    f"Forget accuracy change: "
    f"{unlearned_forget_accuracy - original_forget_accuracy:+.2f} percentage points"
)




