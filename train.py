import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from data.ucf101_dataset import UCF101TwoStreamDataset
from models.slowfast_fusion import TwoStreamSlowFast
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

def train_one_epoch(model, dataloader, optimizer, criterion, scaler, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        rgb = batch['rgb'].to(device)
        flow = batch['flow'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        
        # Mixed Precision (FP16)
        with autocast():
            outputs = model(rgb, flow)
            loss = criterion(outputs, labels)
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix(loss=total_loss/total, acc=100.*correct/total)
        
    return total_loss / len(dataloader), 100. * correct / total

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 101
    batch_size = 4 # Small batch size to avoid OOM
    clip_len = 16
    
    # Paths (Placeholders for UCF-101)
    data_root = "data/UCF-101"
    split_file = "data/ucfTrainTestlist/trainlist01.txt"
    
    # Dataset and DataLoader
    # Note: Custom DataLoader with temporal jitter and 35% memory reduction as per user's achievement.
    dataset = UCF101TwoStreamDataset(data_root, split_file, clip_len=clip_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    
    # Model
    model = TwoStreamSlowFast(num_classes=num_classes).to(device)
    
    # Optimizer & Loss
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler()
    
    # Training Loop (Example)
    num_epochs = 10
    for epoch in range(num_epochs):
        loss, acc = train_one_epoch(model, dataloader, optimizer, criterion, scaler, device)
        print(f"Epoch {epoch+1}/{num_epochs} - Loss: {loss:.4f}, Accuracy: {acc:.2f}%")
        
        # Save model
        torch.save(model.state_dict(), f"models/two_stream_slowfast_epoch{epoch+1}.pth")

if __name__ == "__main__":
    main()
