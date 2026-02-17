import time

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np
import copy
from sklearn.metrics import accuracy_score, classification_report, balanced_accuracy_score

BATCH_SIZE = 50
MAX_ITERATIONS = 13000
LEARNING_RATE = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Running on device: {DEVICE}")


def get_data_loaders():
    transform = transforms.Compose([transforms.ToTensor()])

    full_train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    train_size = int(0.9 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, test_loader


def get_model(architecture_id):
    if architecture_id == 1:
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 10)
        )

    elif architecture_id == 2:
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 200),
            nn.ReLU(),
            nn.Linear(200, 200),
            nn.ReLU(),
            nn.Linear(200, 10)
        )

    elif architecture_id == 3:
        return nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=1, padding='same'),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(32 * 14 * 14, 1024),
            nn.ReLU(),
            nn.Linear(1024, 10)
        )

    elif architecture_id == 4:
        return nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=1, padding='same'),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=5, stride=1, padding='same'),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 1024),
            nn.ReLU(),
            nn.Linear(1024, 10)
        )

    elif architecture_id == 5:
        return nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=1, padding='same'),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=5, stride=1, padding='same'),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Dropout(p=0.5),
            nn.Linear(64 * 7 * 7, 1024),
            nn.ReLU(),
            nn.Linear(1024, 10)
        )


def predict(model, data_loader):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    return np.array(all_preds), np.array(all_labels)


def score(Y_pred, T_true, set_name):
    print(f"\n--- Metrics for {set_name} Set ---")
    acc = accuracy_score(T_true, Y_pred)
    bal_acc = balanced_accuracy_score(T_true, Y_pred)

    print(f"Accuracy: {acc:.4f}")
    print(f"Balanced Accuracy: {bal_acc:.4f}")
    print(f"Classification Report ({set_name}):")
    print(classification_report(T_true, Y_pred, digits=4))

    return bal_acc


def conv_image(model, image_tensor, layer_idx, filter_idx, after_activation=True):
    model.eval()
    if len(image_tensor.shape) == 3:
        image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    _ = model(image_tensor)

    key = f"layer_{layer_idx}"
    if not after_activation:
        key += "_pre_relu"

    if key in activation:
        feature_map = activation[key]

        selected_filter = feature_map[0, filter_idx].cpu()

        plt.figure()
        plt.title(f"Layer {layer_idx} Filter {filter_idx} {'(After ReLU)' if after_activation else '(Before ReLU)'}")
        plt.imshow(selected_filter, cmap='gray')
        plt.colorbar()
        plt.show()
    else:
        print(f"Layer key {key} not found in activations.")


activation = {}


def get_activation(name):
    def hook(model, input, output):
        activation[name] = output.detach()

    return hook


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(model, train_loader, val_loader, arch_id):
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    model.to(DEVICE)
    model.train()

    iter_counter = 0
    train_iter = iter(train_loader)

    start_time = time.time()
    reached_target = False

    while iter_counter < MAX_ITERATIONS:
        try:
            images, labels = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            images, labels = next(train_iter)

        images, labels = images.to(DEVICE), labels.to(DEVICE)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        iter_counter += 1

        if arch_id == 5 and not reached_target and iter_counter % 50 == 0:
            val_preds, val_targets = predict(model, val_loader)
            val_acc = accuracy_score(val_targets, val_preds)

            if val_acc >= 0.997:
                current_time = time.time() - start_time
                print(f"\n" + "!" * 50)
                print(f"[SUCCESS] Arch 5 reached 0.997 Validation Accuracy!")
                print(f"[ITERATION] {iter_counter}")
                print(f"[TIME] {current_time:.2f} seconds")
                print("!" * 50 + "\n")
                reached_target = True

        if iter_counter % 1000 == 0:
            if not (arch_id == 5 and iter_counter % 50 == 0):
                val_preds, val_targets = predict(model, val_loader)
                val_acc = accuracy_score(val_targets, val_preds)

            print(f"   Step {iter_counter}/{MAX_ITERATIONS} | Loss: {loss.item():.4f} | Val Acc: {val_acc:.4f}")


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_data_loaders()

    best_balanced_acc = 0.0
    best_model_weights = None
    best_arch_id = 0

    for arch_id in range(1, 6):
        print("=" * 60)
        print(f"STARTING ARCHITECTURE #{arch_id}")
        print("=" * 60)

        model = get_model(arch_id)

        if arch_id == 5:
            model[0].register_forward_hook(get_activation('layer_0_pre_relu'))
            model[1].register_forward_hook(get_activation('layer_0'))
            model[3].register_forward_hook(get_activation('layer_1_pre_relu'))
            model[4].register_forward_hook(get_activation('layer_1'))

        num_params = count_parameters(model)
        print(f"Total Weights (Parameters + Bias): {num_params}")

        start_time = time.time()
        train_model(model, train_loader, val_loader, arch_id)
        end_time = time.time()

        total_time = end_time - start_time
        print(f"\nTotal Training Time: {total_time:.2f} seconds")

        print("\n>>> Evaluating on TRAIN Set:")
        train_preds, train_targets = predict(model, train_loader)
        score(train_preds, train_targets, "Train")

        print("\n>>> Evaluating on VALIDATION Set:")
        val_preds, val_targets = predict(model, val_loader)
        score(val_preds, val_targets, "Validation")

        print("\n>>> Evaluating on TEST Set:")
        test_preds, test_targets = predict(model, test_loader)

        current_bal_acc = score(test_preds, test_targets, "Test")

        if current_bal_acc > best_balanced_acc:
            print(f"*** New Best Model found! (Arch {arch_id} with {current_bal_acc:.4f}) ***")
            best_balanced_acc = current_bal_acc
            best_arch_id = arch_id
            best_model_weights = copy.deepcopy(model.state_dict())

    print("\n" + "-" * 60 + "\n")

    print("=" * 60)
    print(f"VISUALIZATION FOR BEST ARCHITECTURE (#{best_arch_id})")
    print(f"Best Balanced Accuracy: {best_balanced_acc:.4f}")
    print("=" * 60)

    if best_arch_id >= 3:
        viz_model = get_model(best_arch_id)
        viz_model.load_state_dict(best_model_weights)
        viz_model.to(DEVICE)

        viz_model[0].register_forward_hook(get_activation('layer_0_pre_relu'))
        viz_model[1].register_forward_hook(get_activation('layer_0'))

        if best_arch_id >= 4:
            viz_model[3].register_forward_hook(get_activation('layer_1_pre_relu'))
            viz_model[4].register_forward_hook(get_activation('layer_1'))

        data_iter = iter(test_loader)
        images, labels = next(data_iter)
        test_img = images[0]

        plt.figure()
        plt.title(f"Source Image (Arch {best_arch_id})")
        plt.imshow(test_img.squeeze(), cmap='gray')
        plt.show()

        print("Displaying Conv Layer 1 Visualizations...")
        conv_image(viz_model, test_img, layer_idx=0, filter_idx=0, after_activation=False)
        conv_image(viz_model, test_img, layer_idx=0, filter_idx=0, after_activation=True)

        if best_arch_id >= 4:
            print("Displaying Conv Layer 2 Visualizations...")
            conv_image(viz_model, test_img, layer_idx=1, filter_idx=0, after_activation=False)
            conv_image(viz_model, test_img, layer_idx=1, filter_idx=0, after_activation=True)

        print("Displaying Filter Weights...")
        filters = viz_model[0].weight.data.cpu()
        fig, axes = plt.subplots(1, 5, figsize=(15, 3))
        for i in range(5):
            axes[i].imshow(filters[i, 0, :, :], cmap='gray')
            axes[i].set_title(f"Filter {i}")
        plt.show()

    else:
        print(
            f"The best architecture (#{best_arch_id}) is a simple Neural Network (MLP) without Convolutional layers.")
        print("Visualization skipped as per requirements for 'Convolutional layers'.")
