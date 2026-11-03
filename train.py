import argparse
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, datasets
from models.deit_sparse import build_deit_small_cifar100

def get_dataloaders(data_dir, batch_size=64, num_workers=4):
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    
    transform_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    
    train_set = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=transform_train)
    val_set = datasets.CIFAR100(root=data_dir, train=False, download=True, transform=transform_val)
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return train_loader, val_loader

def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, targets in val_loader:
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
    return total_loss / total, 100.0 * correct / total

def main():
    parser = argparse.ArgumentParser(description="DeiT CIFAR-100 Training & Baseline Evaluation")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"Device Name: {torch.cuda.get_device_name(0)}")

    print("Loading datasets...")
    train_loader, val_loader = get_dataloaders(args.data_dir, args.batch_size)

    print("Building model...")
    model = build_deit_small_cifar100(pretrained=True).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)

    print("Running initial baseline evaluation...")
    val_loss, val_acc = validate(model, val_loader, criterion, device)
    print(f"Baseline Validation Loss: {val_loss:.4f} | Validation Top-1 Acc: {val_acc:.2f}%")

    # Measure memory
    if torch.cuda.is_available():
        print(f"Peak GPU Allocated Memory: {torch.cuda.max_memory_allocated() / (1024**2):.2f} MB")

if __name__ == "__main__":
    main()
