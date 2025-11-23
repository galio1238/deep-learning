import torch
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from torch.nn import Linear
from sklearn.metrics import f1_score, accuracy_score
import numpy as np

# Model definitions matching training
class GCN1LayerGraphClassifier(torch.nn.Module):
    def __init__(self, in_channels, num_classes, hidden_dim=128, dropout=0.5):
        super().__init__()
        self.conv = GCNConv(in_channels, hidden_dim)
        self.dropout = torch.nn.Dropout(dropout)
        self.lin = Linear(hidden_dim, num_classes)
    def forward(self, x, edge_index, batch):
        x = self.conv(x, edge_index)
        x = F.relu(x)
        x = global_mean_pool(x, batch)
        x = self.dropout(x)
        x = self.lin(x)
        return x

class GCN2LayerGraphClassifier(torch.nn.Module):
    def __init__(self, in_channels, num_classes, hidden_dim=256, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_dim)
        self.bn1   = torch.nn.BatchNorm1d(hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.bn2   = torch.nn.BatchNorm1d(hidden_dim)
        self.dropout = torch.nn.Dropout(dropout)
        self.lin = Linear(hidden_dim, num_classes)
    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = global_mean_pool(x, batch)
        x = self.dropout(x)
        x = self.lin(x)
        return x

# Load dataset
name = "ENZYMES"
dataset = TUDataset(root=f'./data/{name}', name=name)

# Use last 10% as test set
num_graphs = len(dataset)
test_size = int(0.1 * num_graphs)
test_indices = list(range(num_graphs - test_size, num_graphs))
test_loader = DataLoader([dataset[i] for i in test_indices], batch_size=32, shuffle=False)

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load models
model1 = GCN1LayerGraphClassifier(dataset.num_node_features, dataset.num_classes).to(device)
model1.load_state_dict(torch.load('best_models/gcn_1_layer.pth', map_location=device))
model1.eval()

model2 = GCN2LayerGraphClassifier(dataset.num_node_features, dataset.num_classes).to(device)
model2.load_state_dict(torch.load('best_models/gcn_2_layer.pth', map_location=device))
model2.eval()

# Evaluation function
def test_model(model, loader):
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.batch)
            preds = out.argmax(dim=1).cpu().numpy()
            labels = data.y.cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    return acc, f1

# Test and print results
acc1, f1_1 = test_model(model1, test_loader)
print(f"GCN-1 Layer: Accuracy = {acc1:.4f}, F1 Score = {f1_1:.4f}")

acc2, f1_2 = test_model(model2, test_loader)
print(f"GCN-2 Layer: Accuracy = {acc2:.4f}, F1 Score = {f1_2:.4f}")
