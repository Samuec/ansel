#!/usr/bin/env python3
"""
GPU Verification Script
Checks if GPU is available and can be accessed.
"""

import sys

def check_pytorch_gpu():
    """Check GPU availability using PyTorch."""
    try:
        import torch
        print("PyTorch version:", torch.__version__)
        
        if torch.cuda.is_available():
            print(f"✓ CUDA is available!")
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  Number of GPUs: {torch.cuda.device_count()}")
            
            for i in range(torch.cuda.device_count()):
                print(f"\n  GPU {i}: {torch.cuda.get_device_name(i)}")
                print(f"    Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")
            
            # Test GPU computation
            print("\n  Testing GPU computation...")
            device = torch.device("cuda:0")
            x = torch.randn(1000, 1000).to(device)
            y = torch.randn(1000, 1000).to(device)
            z = torch.matmul(x, y)
            print("  ✓ GPU computation successful!")
            return True
        else:
            print("✗ CUDA is not available in PyTorch")
            return False
    except ImportError:
        print("PyTorch is not installed")
        return None

def check_tensorflow_gpu():
    """Check GPU availability using TensorFlow."""
    try:
        import tensorflow as tf
        print("\nTensorFlow version:", tf.__version__)
        
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"✓ GPU is available in TensorFlow!")
            print(f"  Number of GPUs: {len(gpus)}")
            
            for i, gpu in enumerate(gpus):
                print(f"\n  GPU {i}: {gpu.name}")
                details = tf.config.experimental.get_device_details(gpu)
                if details:
                    print(f"    Details: {details}")
            
            # Test GPU computation
            print("\n  Testing GPU computation...")
            with tf.device('/GPU:0'):
                a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
                b = tf.constant([[1.0, 1.0], [0.0, 1.0]])
                c = tf.matmul(a, b)
            print("  ✓ GPU computation successful!")
            return True
        else:
            print("✗ No GPU devices found in TensorFlow")
            return False
    except ImportError:
        print("TensorFlow is not installed")
        return None

def check_cuda_direct():
    """Check CUDA availability directly."""
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
        if result.returncode == 0:
            print("\n✓ nvidia-smi output:")
            print(result.stdout)
            return True
        else:
            print("\n✗ nvidia-smi not available")
            return False
    except FileNotFoundError:
        print("\n✗ nvidia-smi command not found")
        return False

def main():
    print("=" * 60)
    print("GPU Verification")
    print("=" * 60)
    
    # Try PyTorch first
    pytorch_result = check_pytorch_gpu()
    
    # Try TensorFlow
    tf_result = check_tensorflow_gpu()
    
    # Try direct CUDA check
    cuda_result = check_cuda_direct()
    
    print("\n" + "=" * 60)
    print("Summary:")
    print("=" * 60)
    
    if pytorch_result is True:
        print("✓ GPU verified via PyTorch")
    elif pytorch_result is False:
        print("✗ GPU not available via PyTorch")
    else:
        print("- PyTorch not installed")
    
    if tf_result is True:
        print("✓ GPU verified via TensorFlow")
    elif tf_result is False:
        print("✗ GPU not available via TensorFlow")
    else:
        print("- TensorFlow not installed")
    
    if cuda_result:
        print("✓ GPU verified via nvidia-smi")
    else:
        print("✗ GPU not verified via nvidia-smi")
    
    # Overall result
    if pytorch_result is True or tf_result is True or cuda_result:
        print("\n✓ GPU is available and accessible!")
        sys.exit(0)
    else:
        print("\n✗ GPU could not be verified")
        sys.exit(1)

if __name__ == "__main__":
    main()

