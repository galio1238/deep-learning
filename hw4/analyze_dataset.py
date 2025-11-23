"""
Script to analyze the ENZYMES dataset from PyTorch Geometric
and answer key questions about its properties.
"""

import torch
from torch_geometric.datasets import TUDataset
from torch_geometric.utils import degree
import numpy as np

# Load the ENZYMES dataset
name = "ENZYMES"
dataset = TUDataset(root=f'./data/{name}', name=name)

print("=" * 80)
print(f"Dataset Analysis: {name}")
print("=" * 80)

# Question 1: How many data samples are included in the dataset?
print(f"\n1) Number of data samples: {len(dataset)}")

# Question 2: Which problem will this dataset try to address?
print(f"\n2) Problem type: Graph Classification")
print(f"   - The ENZYMES dataset is used for graph-level classification tasks.")
print(f"   - It contains protein tertiary structures represented as graphs.")
print(f"   - Task: Classify enzymes into one of 6 EC top-level classes.")

# Question 3: What are nodes, edges and features in your dataset?
print(f"\n3) Dataset structure:")
print(f"   - Number of classes: {dataset.num_classes}")
print(f"   - Number of node features: {dataset.num_node_features}")
print(f"   - Number of edge features: {dataset.num_edge_features}")

# Analyze a sample graph
sample_data = dataset[0]
print(f"\n   Example graph (first sample):")
print(f"   - Number of nodes: {sample_data.num_nodes}")
print(f"   - Number of edges: {sample_data.num_edges}")
print(f"   - Node feature dimension: {sample_data.x.shape}")
print(f"   - Edge index shape: {sample_data.edge_index.shape}")

# Get statistics across all graphs
num_nodes_list = [data.num_nodes for data in dataset]
num_edges_list = [data.num_edges for data in dataset]

print(f"\n   Statistics across all graphs:")
print(f"   - Average number of nodes per graph: {np.mean(num_nodes_list):.2f}")
print(f"   - Average number of edges per graph: {np.mean(num_edges_list):.2f}")
print(f"   - Min/Max nodes: {min(num_nodes_list)}/{max(num_nodes_list)}")
print(f"   - Min/Max edges: {min(num_edges_list)}/{max(num_edges_list)}")

print(f"\n   Interpretation:")
print(f"   - Nodes: Represent atoms or secondary structure elements in proteins")
print(f"   - Edges: Represent spatial proximity or bonds between nodes")
print(f"   - Features: Node attributes describing chemical/structural properties")

# Question 4: Does the dataset have any missing information?
print(f"\n4) Missing information check:")
has_missing = False

for idx, data in enumerate(dataset):
    # Check for NaN values in node features
    if data.x is not None and torch.isnan(data.x).any():
        print(f"   - Graph {idx} has NaN values in node features")
        has_missing = True
    
    # Check for missing node features
    if data.x is None:
        print(f"   - Graph {idx} has missing node features")
        has_missing = True
    
    # Check for missing edge features
    if hasattr(data, 'edge_attr') and data.edge_attr is not None:
        if torch.isnan(data.edge_attr).any():
            print(f"   - Graph {idx} has NaN values in edge features")
            has_missing = True

if not has_missing:
    print(f"   - No missing node features detected")
    print(f"   - All {len(dataset)} graphs have complete node feature matrices")
    
# Check if edge features exist
if dataset[0].edge_attr is None:
    print(f"   - Note: Dataset does not include edge features (only edge connectivity)")

# Question 5: What is the label of this dataset?
print(f"\n5) Dataset labels:")
print(f"   - Label type: Enzyme class (EC top-level classification)")
print(f"   - Number of classes: {dataset.num_classes}")
print(f"   - Classes represent 6 enzyme types: EC1-EC6")

# Get label distribution
labels = [data.y.item() for data in dataset]
label_counts = np.bincount(labels)
print(f"\n   Label distribution:")
for i, count in enumerate(label_counts):
    percentage = (count / len(dataset)) * 100
    print(f"   - Class {i+1}: {count} samples ({percentage:.1f}%)")

# Check for class imbalance
print(f"\n   - Class balance: ", end="")
if max(label_counts) / min(label_counts) > 2:
    print("Imbalanced (may need weighted sampling or loss)")
else:
    print("Relatively balanced")

# Question 6: Train/Validation/Test split
print(f"\n6) Data split recommendation:")
print(f"   - Training: 80% ({int(0.8 * len(dataset))} samples)")
print(f"   - Validation: 10% ({int(0.1 * len(dataset))} samples)")
print(f"   - Testing: 10% ({int(0.1 * len(dataset))} samples)")
print(f"\n   Note: For small datasets like ENZYMES, 10-fold cross-validation")
print(f"   is commonly used instead of a single train/val/test split.")

# Question 7: Data preprocessing recommendations
print(f"\n7) Data preprocessing recommendations:")
print(f"   - Node feature normalization:")
print(f"     • Standardize features (zero mean, unit variance)")
print(f"     • Or normalize to [0, 1] range")
print(f"\n   - Graph-level preprocessing:")
print(f"     • No need to pad (GNNs handle variable-sized graphs)")
print(f"     • Consider adding self-loops for better information aggregation")
print(f"\n   - Data augmentation (optional):")
print(f"     • Node feature perturbation")
print(f"     • Edge dropout")
print(f"     • Subgraph sampling")
print(f"\n   - Batch processing:")
print(f"     • Use PyG's DataLoader with batching")
print(f"     • Creates mini-batches by merging graphs into a disconnected graph")

# Show actual feature statistics for normalization
print(f"\n   Current feature statistics (for normalization):")
all_features = torch.cat([data.x for data in dataset], dim=0)
feature_mean = all_features.mean(dim=0)
feature_std = all_features.std(dim=0)
feature_min = all_features.min(dim=0)[0]
feature_max = all_features.max(dim=0)[0]

print(f"   - Feature means: {feature_mean.numpy()}")
print(f"   - Feature stds: {feature_std.numpy()}")
print(f"   - Feature min values: {feature_min.numpy()}")
print(f"   - Feature max values: {feature_max.numpy()}")

print("\n" + "=" * 80)
print("Analysis complete!")
print("=" * 80)
