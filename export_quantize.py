import torch
from models.deit_sparse import build_deit_small_cifar100

def test_int8_export(model):
    """
    Performs early PyTorch INT8 dynamic/static quantization test to verify operator compatibility on GPU/CPU.
    """
    model.eval()
    quantized_model = torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )
    
    print("Successfully converted linear layers to dynamic INT8 quantization.")
    
    # Dummy inference test
    dummy_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = quantized_model(dummy_input)
    print(f"Quantized output shape: {out.shape}")

if __name__ == "__main__":
    model = build_deit_small_cifar100(pretrained=False)
    test_int8_export(model)
