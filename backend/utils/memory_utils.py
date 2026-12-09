import torch
import gc
import psutil
import os
import logging

logger = logging.getLogger(__name__)

def free_memory():
    """Free unused memory in PyTorch and garbage collector"""
    try:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception as e:
        logger.error(f"Error in free_memory: {e}")

def get_gpu_memory_info():
    """Get current GPU memory usage information"""
    try:
        if torch.cuda.is_available():
            current_device = torch.cuda.current_device()
            total = torch.cuda.get_device_properties(current_device).total_memory
            reserved = torch.cuda.memory_reserved(current_device)
            allocated = torch.cuda.memory_allocated(current_device)
            free = total - reserved

            gpu_info = {
                'total': total / 1024**2,  # Convert to MB
                'reserved': reserved / 1024**2,
                'allocated': allocated / 1024**2,
                'free': free / 1024**2,
                'device_count': torch.cuda.device_count()
            }

            if gpu_info['device_count'] > 1:
                gpu_info['per_device'] = {}
                for i in range(gpu_info['device_count']):
                    gpu_info['per_device'][i] = {
                        'total': torch.cuda.get_device_properties(i).total_memory / 1024**2,
                        'reserved': torch.cuda.memory_reserved(i) / 1024**2,
                        'allocated': torch.cuda.memory_allocated(i) / 1024**2,
                        'free': (torch.cuda.get_device_properties(i).total_memory - 
                                torch.cuda.memory_reserved(i)) / 1024**2
                    }

            return gpu_info
    except Exception as e:
        logger.error(f"Error in get_gpu_memory_info: {e}")
        return None

def get_system_memory_info():
    """Get system memory information"""
    try:
        vm = psutil.virtual_memory()
        swap = psutil.swap_memory()

        return {
            'total': vm.total / 1024**2,  # Convert to MB
            'available': vm.available / 1024**2,
            'used': vm.used / 1024**2,
            'free': vm.free / 1024**2,
            'percent': vm.percent,
            'swap_total': swap.total / 1024**2,
            'swap_used': swap.used / 1024**2,
            'swap_free': swap.free / 1024**2,
            'swap_percent': swap.percent
        }
    except Exception as e:
        logger.error(f"Error in get_system_memory_info: {e}")
        return None

def print_memory_status():
    """Print current memory status"""
    try:
        gpu_info = get_gpu_memory_info()
        sys_info = get_system_memory_info()

        print("\n=== Memory Status ===")
        
        if gpu_info:
            print("\nGPU Memory:")
            print(f"Total: {gpu_info['total']:.2f} MB")
            print(f"Reserved: {gpu_info['reserved']:.2f} MB")
            print(f"Allocated: {gpu_info['allocated']:.2f} MB")
            print(f"Free: {gpu_info['free']:.2f} MB")

            if gpu_info.get('per_device'):
                print("\nPer GPU Device Memory:")
                for device_id, device_info in gpu_info['per_device'].items():
                    print(f"\nGPU {device_id}:")
                    print(f"Total: {device_info['total']:.2f} MB")
                    print(f"Reserved: {device_info['reserved']:.2f} MB")
                    print(f"Allocated: {device_info['allocated']:.2f} MB")
                    print(f"Free: {device_info['free']:.2f} MB")

        if sys_info:
            print("\nSystem Memory:")
            print(f"Total: {sys_info['total']:.2f} MB")
            print(f"Available: {sys_info['available']:.2f} MB")
            print(f"Used: {sys_info['used']:.2f} MB")
            print(f"Free: {sys_info['free']:.2f} MB")
            print(f"Usage: {sys_info['percent']}%")

            print("\nSwap Memory:")
            print(f"Total: {sys_info['swap_total']:.2f} MB")
            print(f"Used: {sys_info['swap_used']:.2f} MB")
            print(f"Free: {sys_info['swap_free']:.2f} MB")
            print(f"Usage: {sys_info['swap_percent']}%")

        print("===================\n")

    except Exception as e:
        logger.error(f"Error in print_memory_status: {e}")

def is_memory_available(required_memory_mb=0):
    """Check if there's enough available memory"""
    try:
        gpu_info = get_gpu_memory_info()
        sys_info = get_system_memory_info()

        if gpu_info and torch.cuda.is_available():
            gpu_available = gpu_info['free']
            if gpu_available < required_memory_mb:
                logger.warning(f"Insufficient GPU memory. Available: {gpu_available:.2f}MB, Required: {required_memory_mb}MB")
                return False

        if sys_info:
            sys_available = sys_info['available']
            if sys_available < required_memory_mb:
                logger.warning(f"Insufficient system memory. Available: {sys_available:.2f}MB, Required: {required_memory_mb}MB")
                return False

        return True

    except Exception as e:
        logger.error(f"Error checking memory availability: {e}")
        return False