from contextlib import nullcontext
import importlib

import torch


def import_torch_npu(required=False):
    try:
        return importlib.import_module('torch_npu')
    except ImportError as exc:
        if required:
            raise ImportError(
                'Ascend NPU backend requires torch_npu. Install the torch_npu wheel that matches '
                'your CANN, Python and PyTorch versions, then source Ascend set_env.sh.'
            ) from exc
        return None


def get_npu_module(required=False):
    torch_npu = import_torch_npu(required=required)
    npu_module = getattr(torch, 'npu', None)
    if npu_module is None and torch_npu is not None:
        npu_module = getattr(torch_npu, 'npu', None)
    if required and npu_module is None:
        raise RuntimeError('torch_npu is installed, but no torch.npu backend was registered.')
    return npu_module


def npu_is_available():
    npu_module = get_npu_module(required=False)
    if npu_module is None:
        return False
    if hasattr(npu_module, 'is_available'):
        try:
            return bool(npu_module.is_available())
        except Exception:
            return False
    if hasattr(npu_module, 'device_count'):
        try:
            return int(npu_module.device_count()) > 0
        except Exception:
            return False
    return False


def parse_device_ids(raw_ids):
    if raw_ids is None:
        return []
    if isinstance(raw_ids, (list, tuple)):
        ids = [int(x) for x in raw_ids]
    else:
        ids = [int(x.strip()) for x in str(raw_ids).split(',') if x.strip()]
    return [device_id for device_id in ids if device_id >= 0]


def setup_device(opt):
    requested_backend = getattr(opt, 'device_backend', 'npu').lower()
    if requested_backend not in ('auto', 'npu', 'cuda', 'cpu'):
        raise ValueError('Unsupported --device_backend: {}'.format(requested_backend))

    raw_ids = getattr(opt, 'device_ids', None)
    if raw_ids is None:
        raw_ids = getattr(opt, 'gpu_ids', '0')
    device_ids = parse_device_ids(raw_ids)

    backend = requested_backend
    if backend == 'auto':
        if npu_is_available():
            backend = 'npu'
        elif torch.cuda.is_available():
            backend = 'cuda'
        else:
            backend = 'cpu'

    if backend == 'npu':
        if not device_ids:
            device_ids = [0]
        npu_module = get_npu_module(required=True)
        if hasattr(npu_module, 'is_available') and not npu_module.is_available():
            raise RuntimeError('Ascend NPU backend was requested, but no NPU device is available.')
        if hasattr(npu_module, 'set_device'):
            try:
                npu_module.set_device('npu:{}'.format(device_ids[0]))
            except TypeError:
                npu_module.set_device(device_ids[0])
        device = torch.device('npu:{}'.format(device_ids[0]))
    elif backend == 'cuda':
        if not device_ids:
            device_ids = [0]
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA backend was requested, but CUDA is not available.')
        torch.cuda.set_device(device_ids[0])
        device = torch.device('cuda:{}'.format(device_ids[0]))
    else:
        device_ids = []
        device = torch.device('cpu')

    opt.device_backend = backend
    opt.device_ids = device_ids
    opt.gpu_ids = device_ids  # legacy name kept for older training code paths.
    opt.device = device
    return opt


def seed_accelerator(device_type, seed, cudnn_benchmark=True):
    if device_type == 'cuda':
        torch.backends.cudnn.deterministic = not cudnn_benchmark
        torch.backends.cudnn.benchmark = cudnn_benchmark
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        return

    if device_type == 'npu':
        npu_module = get_npu_module(required=False)
        if npu_module is None:
            return
        for fn_name in ('manual_seed', 'manual_seed_all'):
            fn = getattr(npu_module, fn_name, None)
            if fn is not None:
                fn(seed)


def get_npu_amp(required=False):
    torch_npu = import_torch_npu(required=required)
    candidates = []
    npu_module = get_npu_module(required=False)
    if npu_module is not None:
        candidates.append(getattr(npu_module, 'amp', None))
    if torch_npu is not None:
        candidates.append(getattr(getattr(torch_npu, 'npu', None), 'amp', None))
    for amp_module in candidates:
        if amp_module is not None:
            return amp_module
    if required:
        raise RuntimeError('torch_npu.npu.amp is required for NPU mixed precision, but it was not found.')
    return None


def create_grad_scaler(device_type, enabled):
    if not enabled:
        return None
    if device_type == 'cuda':
        if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
            try:
                return torch.amp.GradScaler('cuda')
            except TypeError:
                return torch.amp.GradScaler()
        return getattr(getattr(torch, 'cuda'), 'amp').GradScaler()
    if device_type == 'npu':
        amp_module = get_npu_amp(required=True)
        return amp_module.GradScaler()
    return None


def autocast_context(device_type, enabled):
    if not enabled:
        return nullcontext()
    if device_type == 'cuda':
        if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
            try:
                return torch.amp.autocast('cuda')
            except TypeError:
                return torch.amp.autocast(device_type='cuda')
        return getattr(getattr(torch, 'cuda'), 'amp').autocast()
    if device_type == 'npu':
        amp_module = get_npu_amp(required=True)
        return amp_module.autocast()
    return nullcontext()


def use_non_blocking_transfer(device_type):
    return device_type in ('cuda', 'npu')
