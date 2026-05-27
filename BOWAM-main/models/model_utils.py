import torch

from models import resnet
from models.test import backbone_convnext_timm


def init_net(net, opt):
    device_ids = getattr(opt, 'device_ids', getattr(opt, 'gpu_ids', []))
    net = net.to(opt.device)
    if opt.device.type in ('cuda', 'npu') and len(device_ids) > 1:
        net = torch.nn.DataParallel(net, device_ids=device_ids)
    return net


def get_model(opt):
    if opt.model == 'resnet18':
        net = resnet.resnet18(opt)
    elif opt.model == 'resnet50':
        net = resnet.resnet50(opt)
    elif opt.model == 'convnext_tiny':
        net = backbone_convnext_timm.convnext_tiny(opt)
    else:
        raise NotImplementedError('model [%s] is not implemented' % opt.model)
    return init_net(net, opt)
