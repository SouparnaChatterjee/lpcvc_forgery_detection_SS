# save as: src/utils/model_export.py

import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional, Tuple
import json

def export_model_for_inference(
    model: nn.Module,
    save_dir: str = "models/exported",
    model_name: str = "forgery_detector",
    input_size: Tuple[int, int, int, int] = (1, 3, 224, 224),
    export_onnx: bool = True,
    export_torchscript: bool = True
):
    """
    Export trained model for inference.
    
    Args:
        model: Trained PyTorch model
        save_dir: Directory to save exported models
        model_name: Base name for exported files
        input_size: Input tensor shape (B, C, H, W)
        export_onnx: Export to ONNX format
        export_torchscript: Export to TorchScript format
    """
    
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    model.eval()
    model.cpu()
    
    dummy_input = torch.randn(input_size)
    
    print(f"\nExporting model: {model_name}")
    print(f"Input shape: {input_size}")
    
    exported_files = {}
    
    # Export to TorchScript
    if export_torchscript:
        try:
            print("\n1. Exporting to TorchScript...")
            
            # Trace the model
            traced_model = torch.jit.trace(model, dummy_input)
            
            # Save traced model
            ts_path = save_path / f"{model_name}_traced.pt"
            traced_model.save(str(ts_path))
            
            # Verify
            loaded = torch.jit.load(str(ts_path))
            with torch.no_grad():
                orig_out = model(dummy_input)
                loaded_out = loaded(dummy_input)
                diff = (orig_out - loaded_out).abs().max().item()
            
            print(f"   ✓ Saved to: {ts_path}")
            print(f"   ✓ Verification: max diff = {diff:.6f}")
            
            exported_files['torchscript'] = str(ts_path)
            
        except Exception as e:
            print(f"   ✗ TorchScript export failed: {e}")
    
    # Export to ONNX
    if export_onnx:
        try:
            print("\n2. Exporting to ONNX...")
            
            onnx_path = save_path / f"{model_name}.onnx"
            
            torch.onnx.export(
                model,
                dummy_input,
                str(onnx_path),
                export_params=True,
                opset_version=13,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={
                    'input': {0: 'batch_size'},
                    'output': {0: 'batch_size'}
                }
            )
            
            # Verify with ONNX Runtime if available
            try:
                import onnxruntime as ort
                
                ort_session = ort.InferenceSession(str(onnx_path))
                ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}
                ort_output = ort_session.run(None, ort_inputs)[0]
                
                with torch.no_grad():
                    pytorch_output = model(dummy_input).numpy()
                
                diff = abs(pytorch_output - ort_output).max()
                print(f"   ✓ Saved to: {onnx_path}")
                print(f"   ✓ ONNX Runtime verification: max diff = {diff:.6f}")
                
            except ImportError:
                print(f"   ✓ Saved to: {onnx_path}")
                print(f"   ⚠ ONNX Runtime not available for verification")
            
            exported_files['onnx'] = str(onnx_path)
            
        except Exception as e:
            print(f"   ✗ ONNX export failed: {e}")
    
    # Save model info
    info_path = save_path / f"{model_name}_info.json"
    model_info = {
        'architecture': getattr(model, 'architecture', 'unknown'),
        'num_classes': getattr(model, 'num_classes', 2),
        'input_size': list(input_size),
        'exported_files': exported_files
    }
    
    with open(info_path, 'w') as f:
        json.dump(model_info, f, indent=2)
    
    print(f"\n3. Model info saved to: {info_path}")
    
    # Calculate file sizes
    print("\nExported file sizes:")
    for name, path in exported_files.items():
        size_mb = Path(path).stat().st_size / (1024 ** 2)
        print(f"  {name}: {size_mb:.2f} MB")
    
    return exported_files


def load_exported_model(
    model_path: str,
    model_type: str = "torchscript"
) -> nn.Module:
    """
    Load an exported model.
    
    Args:
        model_path: Path to exported model
        model_type: Type of model ('torchscript' or 'onnx')
        
    Returns:
        Loaded model ready for inference
    """
    
    if model_type == "torchscript":
        model = torch.jit.load(model_path)
        model.eval()
        return model
    
    elif model_type == "onnx":
        import onnxruntime as ort
        return ort.InferenceSession(model_path)
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Test export with a model
    from src.inference.model_factory import create_model
    
    print("Testing model export...")
    
    model = create_model(architecture="mobilenetv3_small")
    
    # Check if trained model exists
    trained_path = Path("models/checkpoints/best_model.pth")
    if trained_path.exists():
        print(f"Loading trained weights from {trained_path}")
        checkpoint = torch.load(trained_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        print("Using untrained model for export test")
    
    exported = export_model_for_inference(
        model=model,
        save_dir="models/exported",
        model_name="forgery_detector_baseline"
    )
    
    print("\n✓ Export complete!")