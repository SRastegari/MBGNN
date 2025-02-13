import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class GNNClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super(GNNClassifier, self).__init__()
        self.layers = nn.ModuleList()
        # Build SAGEConv layers.
        for i in range(num_layers):
            if i == 0:
                self.layers.append(SAGEConv(input_dim, hidden_dim))
            else:
                self.layers.append(SAGEConv(hidden_dim, hidden_dim))
        self.layer_out = SAGEConv(hidden_dim, output_dim)

        self.bacth_norrms = torch.nn.ModuleList()

        for i in range(num_layers):
            self.bacth_norrms.append(torch.nn.BatchNorm1d(hidden_dim))
        
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            x = self.bacth_norrms[i](x)
            x = F.relu(x)

        out = self.layer_out(x, edge_index)
        return out