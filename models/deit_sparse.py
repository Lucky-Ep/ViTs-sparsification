import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class SparseFFN(nn.Module):
    """
    FFN block adapted for group sparsification and structural compaction.
    Group structure per intermediate neuron i:
    - Row i of fc1 weight (and bias i)
    - Column i of fc2 weight
    """
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features * 4
        
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

    def get_group_norms(self):
        """Calculates L2 norms for each neuron group in the FFN."""
        # fc1.weight: [hidden_features, in_features]
        # fc2.weight: [out_features, hidden_features]
        w1_norm = torch.norm(self.fc1.weight, p=2, dim=1) # [hidden_features]
        w2_norm = torch.norm(self.fc2.weight, p=2, dim=0) # [hidden_features]
        b1_norm = torch.abs(self.fc1.bias) if self.fc1.bias is not None else 0
        
        group_norms = torch.sqrt(w1_norm**2 + w2_norm**2 + b1_norm**2)
        return group_norms

    def apply_group_soft_threshold(self, lr, gamma):
        """Applies proximal soft-thresholding step to neuron groups."""
        with torch.no_grad():
            gn = self.get_group_norms()
            shrinkage = torch.clamp(1.0 - (lr * gamma) / (gn + 1e-8), min=0.0)
            
            # Apply scaling factor to rows of W1, bias of W1, and cols of W2
            self.fc1.weight.mul_(shrinkage.unsqueeze(1))
            if self.fc1.bias is not None:
                self.fc1.bias.mul_(shrinkage)
            self.fc2.weight.mul_(shrinkage.unsqueeze(0))

    def compact(self, keep_mask):
        """Rebuilds linear layers based on boolean keep_mask."""
        keep_indices = torch.where(keep_mask)[0]
        new_hidden = len(keep_indices)
        
        in_dim = self.fc1.in_features
        out_dim = self.fc2.out_features
        
        new_fc1 = nn.Linear(in_dim, new_hidden)
        new_fc2 = nn.Linear(new_hidden, out_dim)
        
        with torch.no_grad():
            new_fc1.weight.copy_(self.fc1.weight[keep_indices, :])
            if self.fc1.bias is not None:
                new_fc1.bias.copy_(self.fc1.bias[keep_indices])
            new_fc2.weight.copy_(self.fc2.weight[:, keep_indices])
            if self.fc2.bias is not None:
                new_fc2.bias.copy_(self.fc2.bias)
                
        self.fc1 = new_fc1
        self.fc2 = new_fc2

def build_deit_small_cifar100(pretrained=True):
    """Loads DeiT-Small and adapts head for CIFAR-100 (100 classes)."""
    model = timm.create_model('deit_small_patch16_224', pretrained=pretrained, num_classes=100)
    return model
