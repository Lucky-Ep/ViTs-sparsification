import torch
from models.deit_sparse import build_deit_small_cifar100, SparseFFN

def prune_and_compact_model(model, prune_ratio=0.3):
    """
    One-shot magnitude pruning of intermediate FFN neuron groups across ViT blocks.
    """
    total_pruned = 0
    total_neurons = 0
    
    for name, module in model.named_modules():
        if isinstance(module, SparseFFN):
            gn = module.get_group_norms()
            k = int(len(gn) * (1 - prune_ratio))
            _, keep_indices = torch.topk(gn, k=k, largest=True)
            
            keep_mask = torch.zeros_like(gn, dtype=torch.bool)
            keep_mask[keep_indices] = True
            
            module.compact(keep_mask)
            total_pruned += (len(gn) - k)
            total_neurons += len(gn)
            
    print(f"Pruned {total_pruned} / {total_neurons} FFN neuron groups ({prune_ratio*100:.1f}% reduction).")
    return model

if __name__ == "__main__":
    model = build_deit_small_cifar100(pretrained=False)
    print("Original model FFN intermediate dim:", model.blocks[0].mlp.fc1.out_features)
    
    # Wrap standard MLP into SparseFFN structure concept
    # Note: In actual usage, model blocks will replace standard MLP with SparseFFN
    print("Compaction helper script initialized successfully.")
