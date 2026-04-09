import os
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, accuracy_score

# ==========================================
# SECTION 1: MODEL DEFINITION
# ==========================================
class VibrationCNN(nn.Module):
    def __init__(self):
        super(VibrationCNN, self).__init__()
        
        # Architecture (Refined & Stable)
        
        # Block 1
        # Input shape: (batch, 1, 1024)
        self.block1 = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=63, padding=31, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2)
        ) # Output: (batch, 32, 512)
        
        # Block 2
        self.block2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=31, padding=15, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2)
        ) # Output: (batch, 64, 256)
        
        # Block 3
        self.block3 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=15, padding=7, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2)
        ) # Output: (batch, 128, 128)
        
        # Block 4
        self.block4 = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2)
        ) # Output: (batch, 128, 64)
        
        # Global Average Pooling inside forward
        
        # Embedding Layer
        self.embedding = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Multi-Task Heads
        # Regression Head
        self.regression_head = nn.Linear(128, 1)
        # Classification Head
        self.classification_head = nn.Linear(128, 5)

    def forward(self, x):
        # x is (batch, 1, 1024)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        
        # Global Average Pooling
        # x shape right now: (batch, 128, 64)
        x = torch.mean(x, dim=2) # -> (batch, 128)
        
        # Embedding
        x = self.embedding(x) # -> (batch, 128)
        
        # Outputs
        health_score = self.regression_head(x) # -> (batch, 1)
        fault_type = self.classification_head(x)   # -> (batch, 5)
        
        return health_score, fault_type

# ==========================================
# SECTION 2, 4, 5: DATA LOADING, WINDOWING, LABELS
# ==========================================
class BearingDataset(Dataset):
    def __init__(self, file_paths, window_size=1024, stride=512):
        self.windows = []
        self.health_scores = []
        self.fault_types = []
        
        for file_path in file_paths:
            df = pd.read_csv(file_path)
            
            # Extract Vibration column (using Accelerometer column as standard for vibration)
            vibration = df['Accelerometer'].values
            health = df['Health_Score'].values
            fault = df['Fault_Type'].values
            
            # Create windows
            num_windows = (len(vibration) - window_size) // stride + 1
            for i in range(num_windows):
                start = i * stride
                end = start + window_size
                
                window_data = vibration[start:end]
                # Inherit label from the end of the window
                window_health = health[end - 1]
                window_fault = fault[end - 1]
                
                self.windows.append(window_data)
                self.health_scores.append(window_health)
                self.fault_types.append(window_fault)
                
        self.windows = np.array(self.windows)
        self.health_scores = np.array(self.health_scores)
        self.fault_types = np.array(self.fault_types)
        
    def __len__(self):
        return len(self.windows)
    
    def __getitem__(self, idx):
        x = self.windows[idx]
        # Reshape to (1, 1024)
        x = np.expand_dims(x, axis=0)
        
        y_health = self.health_scores[idx]
        y_fault = self.fault_types[idx]
        
        return (torch.tensor(x, dtype=torch.float32), 
                torch.tensor(y_health, dtype=torch.float32), 
                torch.tensor(y_fault, dtype=torch.long))

# ==========================================
# TRAINING SCRIPT
# ==========================================
def main():
    # Paths
    dataset_dir = 'dataset_split/training/'
    
    # SECTION 2: Load all CSVs
    all_files = glob.glob(os.path.join(dataset_dir, '*.csv'))
    print(f"Found {len(all_files)} files in {dataset_dir}")
    
    if len(all_files) == 0:
        print("Error: No CSV files found. Please check data path.")
        return
        
    # SECTION 3: VALIDATION SPLIT (CRITICAL)
    # Split by bearing, NOT windows: 13 training, 3 validation
    train_files, val_files = train_test_split(all_files, test_size=3, random_state=42)
    print(f"Training on {len(train_files)} bearings.")
    print(f"Validating on {len(val_files)} bearings.")
    
    print("\nCreating datasets (this may take a moment)...")
    train_dataset = BearingDataset(train_files, window_size=1024, stride=512)
    val_dataset = BearingDataset(val_files, window_size=1024, stride=512)
    print(f"Total training windows: {len(train_dataset)}")
    print(f"Total validation windows: {len(val_dataset)}\n")
    
    # SECTION 6: TRAINING SETUP
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using compute device: {device}\n")
    
    model = VibrationCNN().to(device)
    
    mse_loss_fn = nn.MSELoss()
    ce_loss_fn = nn.CrossEntropyLoss()
    
    alpha = 1.0
    beta = 1.0
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    # Checkpointing and Early Stopping Setup
    max_epochs = 100
    patience = 10
    best_val_loss = float('inf')
    epochs_no_improve = 0
    checkpoint_path = 'best_model.pth'
    
    # SECTION 11: LOGGING
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': []
    }
    
    print("Starting training...")
    
    # SECTION 7: TRAINING LOOP
    for epoch in range(1, max_epochs + 1):
        # 🔹 Training Phase
        model.train()
        train_loss_total = 0.0
        train_preds_fault = []
        train_true_fault = []
        
        for batch_x, batch_health, batch_fault in train_loader:
            batch_x = batch_x.to(device)
            batch_health = batch_health.to(device)
            batch_fault = batch_fault.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            out_health, out_fault = model(batch_x)
            out_health = out_health.view(-1) # Flatten (batch_size, 1) -> (batch_size,)
            
            # Compute loss
            mse_loss = mse_loss_fn(out_health, batch_health)
            ce_loss = ce_loss_fn(out_fault, batch_fault)
            
            loss = alpha * mse_loss + beta * ce_loss
            
            # Backpropagation
            loss.backward()
            
            # Update weights
            optimizer.step()
            
            train_loss_total += loss.item() * batch_x.size(0)
            
            # For accuracy
            preds = torch.argmax(out_fault, dim=1)
            train_preds_fault.extend(preds.cpu().numpy())
            train_true_fault.extend(batch_fault.cpu().numpy())
            
        avg_train_loss = train_loss_total / len(train_dataset)
        train_acc = accuracy_score(train_true_fault, train_preds_fault)
        
        # 🔹 Validation Phase
        model.eval()
        val_loss_total = 0.0
        val_preds_fault = []
        val_true_fault = []
        val_preds_health = []
        val_true_health = []
        
        with torch.no_grad():
            for batch_x, batch_health, batch_fault in val_loader:
                batch_x = batch_x.to(device)
                batch_health = batch_health.to(device)
                batch_fault = batch_fault.to(device)
                
                # Forward pass
                out_health, out_fault = model(batch_x)
                out_health = out_health.view(-1)
                
                # Compute loss
                mse_loss = mse_loss_fn(out_health, batch_health)
                ce_loss = ce_loss_fn(out_fault, batch_fault)
                loss = alpha * mse_loss + beta * ce_loss
                
                val_loss_total += loss.item() * batch_x.size(0)
                
                # Collect predictions
                preds = torch.argmax(out_fault, dim=1)
                val_preds_fault.extend(preds.cpu().numpy())
                val_true_fault.extend(batch_fault.cpu().numpy())
                
                val_preds_health.extend(out_health.cpu().numpy())
                val_true_health.extend(batch_health.cpu().numpy())
                
        avg_val_loss = val_loss_total / len(val_dataset)
        val_acc = accuracy_score(val_true_fault, val_preds_fault)
        val_mae = mean_absolute_error(val_true_health, val_preds_health)
        
        # Logging history
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        # SECTION 8: METRICS
        print(f"Epoch {epoch}/{max_epochs}:")
        print(f"  Train Loss: {avg_train_loss:.4f} | Train Accuracy: {train_acc:.4f}")
        print(f"  Validation Loss: {avg_val_loss:.4f} | Validation Accuracy: {val_acc:.4f} | Validation MAE: {val_mae:.4f}")
        
        # SECTION 10: MODEL CHECKPOINTING & SECTION 9: EARLY STOPPING
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
            print("  [*] Model improved. Saved checkpoint to best_model.pth.")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  [!] Early stopping triggered. No improvement for {patience} epochs.")
                break
                
    # SECTION 12: VISUALIZATION
    plt.figure(figsize=(12, 5))
    
    # 1. Loss Curve
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # 2. Accuracy Curve
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Accuracy')
    plt.plot(history['val_acc'], label='Validation Accuracy')
    plt.title('Accuracy Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_curves.png')
    print("\nSaved training curves to 'training_curves.png'")
    
    # SECTION 13: FINAL EVALUATION
    print("\nEvaluating best saved model...")
    # Load best saved model
    model.load_state_dict(torch.load(checkpoint_path))
    model.eval()
    
    final_val_loss = 0.0
    final_preds_fault = []
    final_true_fault = []
    final_preds_health = []
    final_true_health = []
    
    with torch.no_grad():
        for batch_x, batch_health, batch_fault in val_loader:
            batch_x = batch_x.to(device)
            batch_health = batch_health.to(device)
            batch_fault = batch_fault.to(device)
            
            out_health, out_fault = model(batch_x)
            out_health = out_health.view(-1)
            
            mse_loss = mse_loss_fn(out_health, batch_health)
            ce_loss = ce_loss_fn(out_fault, batch_fault)
            loss = alpha * mse_loss + beta * ce_loss
            
            final_val_loss += loss.item() * batch_x.size(0)
            
            preds = torch.argmax(out_fault, dim=1)
            final_preds_fault.extend(preds.cpu().numpy())
            final_true_fault.extend(batch_fault.cpu().numpy())
            
            final_preds_health.extend(out_health.cpu().numpy())
            final_true_health.extend(batch_health.cpu().numpy())
            
    final_val_loss /= len(val_dataset)
    final_val_acc = accuracy_score(final_true_fault, final_preds_fault)
    final_val_mae = mean_absolute_error(final_true_health, final_preds_health)
    
    print("====================================")
    print("FINAL EVALUATION ON VALIDATION SET")
    print(f"  Final Validation Loss: {final_val_loss:.4f}")
    print(f"  Final Validation Accuracy: {final_val_acc:.4f}")
    print(f"  Final Validation MAE: {final_val_mae:.4f}")
    print("====================================")

if __name__ == "__main__":
    main()
