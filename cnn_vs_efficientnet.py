import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform_train = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

transform_test = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
test_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

num_classes = 10


class CustomCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def train_and_eval(model, epochs=3, lr=1e-3):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    accuracies = []
    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        acc = 100.0 * correct / total
        accuracies.append(acc)
        print(f"Epoch {epoch+1}/{epochs} - Test Acc: {acc:.2f}%")

    return accuracies


def main():
    epochs = 3

    print("=== Training Custom CNN ===")
    cnn_model = CustomCNN(num_classes=num_classes)
    cnn_acc = train_and_eval(cnn_model, epochs=epochs, lr=1e-3)

    print("\n=== Training EfficientNet-B0 (Pretrained) ===")
    eff_model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    eff_model.classifier[1] = nn.Linear(eff_model.classifier[1].in_features, num_classes)
    eff_acc = train_and_eval(eff_model, epochs=epochs, lr=3e-4)

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, epochs + 1), cnn_acc, marker="o", label="Custom CNN")
    plt.plot(range(1, epochs + 1), eff_acc, marker="s", label="EfficientNet-B0")
    plt.title("Test Accuracy Comparison: CNN vs EfficientNet-B0")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig("comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\nSummary:")
    print(f"Custom CNN Final Acc: {cnn_acc[-1]:.2f}%")
    print(f"EfficientNet-B0 Final Acc: {eff_acc[-1]:.2f}%")


if __name__ == "__main__":
    main()