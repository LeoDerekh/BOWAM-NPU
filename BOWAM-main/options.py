import argparse
import os
from datetime import datetime
import time
import torch
import random
import numpy as np
import sys

from device_utils import seed_accelerator, setup_device


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ('yes', 'true', 't', '1', 'y'):
        return True
    if value in ('no', 'false', 'f', '0', 'n'):
        return False
    raise argparse.ArgumentTypeError('boolean value expected')


class Options(object):
    """docstring for Options"""

    def __init__(self):
        super(Options, self).__init__()

    def initialize(self):
        parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        parser.add_argument('--mode', type=str, default='train', help='Mode of code. [train|test]')
        parser.add_argument('--name', type=str, default=None, help='run name; set this to resume a previous run directory.')
        parser.add_argument('--model', type=str, default='convnext_tiny',
                            help='[resnet18|MMNet], see model.__init__ from more details.')
        parser.add_argument('--input_type', type=str, default='flow', help='[flow|apex|on_apex]')
        parser.add_argument('--loso', type=bool, default=True, help='loso.')
        parser.add_argument('--dataset', type=str, default='cde', help='name of dataset.[casme2|samm|smic|mmew|cde]')
        parser.add_argument('--num_classes', type=int, default=3, help='num_classes.')
        parser.add_argument('--pretrained', type=str, default='imagenet', help='[imagenet|miex|no].')
        parser.add_argument('--pretrained_path', type=str, default='', help='optional local pretrained checkpoint path.')
        parser.add_argument('--timm_model_name', type=str, default='convnext_tiny.in12k_ft_in1k', help='timm model name for ImageNet initialization.')
        parser.add_argument('--hf_home', type=str, default='./hf_home', help='HuggingFace/timm cache root.')
        parser.add_argument('--hf_endpoint', type=str, default='https://hf-mirror.com', help='HuggingFace endpoint mirror.')
        parser.add_argument('--lucky_seed', type=int, default=42, help='seed for random initialize, 0 to use current time.')

        parser.add_argument('--data_root', default="./ME_DATA", help='path to the ME_DATA directory.')
        parser.add_argument('--data_apex_frame_path', default="./cde_apex_optical_flow.csv")
        parser.add_argument('--data_n_frames_path', default="./cde_4_frames_optical_flow.csv")
        parser.add_argument('--scale_factor', type=float, default=1.0)
        parser.add_argument('--use_ema', type=bool, default=False, help='use EMA.')
        parser.add_argument('--ema_decay', type=float, default=0.9, help='EMA decay.')

        parser.add_argument('--sub_val', default=0, type=int, help='the subject used to validate in LOSO')

        parser.add_argument('--batch_size', type=int, default=32, help='input batch size.')
        parser.add_argument('--n_workers', type=int, default=4, help='number of workers to load data.')
        parser.add_argument('--prefetch_factor', type=int, default=4, help='DataLoader prefetch factor when workers > 0.')
        parser.add_argument('--persistent_workers', type=str2bool, default=True, help='keep DataLoader workers alive across epochs.')

        parser.add_argument('--device_backend', type=str, default='npu', choices=['auto', 'npu', 'cuda', 'cpu'], help='accelerator backend.')
        parser.add_argument('--device_ids', type=str, default=None, help='device ids, e.g. 0 or 0,1; default follows --gpu_ids.')
        parser.add_argument('--gpu_ids', type=str, default='0', help='legacy alias for --device_ids; -1 for cpu when --device_backend cpu.')
        parser.add_argument('--ckpt_dir', type=str, default="./checkpoints", help='directory to save check points.')
        parser.add_argument('--results', type=str, default='./results', help='directory to save result.')
        parser.add_argument('--log_file', type=str, default="logs.txt", help='logs file')
        parser.add_argument('--opt_file', type=str, default="opt.txt", help='options file')

        # train options
        parser.add_argument('--init_type', type=str, default='normal',
                            help='network initialization [normal|xavier|kaiming|orthogonal]')
        parser.add_argument('--init_gain', type=float, default=0.02,
                            help='scaling factor for normal, xavier and orthogonal.')
        parser.add_argument('--norm', type=str, default='batch',
                            help='instance normalization or batch normalization [batch|instance|none] resnet:none==batch')
        parser.add_argument('--optimizer', type=str, default='adamw', help='optimizer: adam|adamw')
        parser.add_argument('--beta1', type=float, default=0.5, help='momentum term of adam')
        parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight decay term of adam|adamw')
        parser.add_argument('--lr', type=float, default=1e-4, help='initial learning rate')
        parser.add_argument('--lr_policy', type=str, default='exponential',
                            help='learning rate policy: lambda|step|plateau|cosine|exponential')
        parser.add_argument('--exponential_gamma', type=float, default=0.987)

        parser.add_argument('--epochs', type=int, default=100, help='number of total epochs to run')
        parser.add_argument('--spatial_kernel_size', type=int, default=3, help='spatial attention kernel size in WADM.')
        parser.add_argument('--max_loso_subjects', type=int, default=0, help='limit LOSO folds for quick experiments; 0 means all.')
        parser.add_argument('--loso_subject_indices', type=str, default='', help='comma-separated LOSO subject indices to run, e.g. 0,10,20.')
        parser.add_argument('--loso_subject_stride', type=int, default=0, help='run every Nth LOSO subject when > 1; 0 disables stride sampling.')
        parser.add_argument('--loso_subject_offset', type=int, default=0, help='start offset for --loso_subject_stride sampling.')
        parser.add_argument('--monitor_gpu', type=str2bool, default=True, help='record accelerator utilization during training.')
        parser.add_argument('--monitor_interval', type=float, default=5.0, help='seconds between accelerator monitor samples.')
        parser.add_argument('--cudnn_benchmark', type=str2bool, default=True, help='enable cudnn benchmark when using CUDA.')
        parser.add_argument('--val_random_rotation', type=str2bool, default=True, help='keep original random rotation in validation transforms.')
        parser.add_argument('--image_norm', type=str, default='half', choices=['half', 'imagenet'],
                            help='image normalization statistics: half uses mean/std 0.5, imagenet uses ImageNet mean/std.')
        parser.add_argument('--save_ckpt', type=str2bool, default=True, help='save best checkpoint for each LOSO fold.')
        parser.add_argument('--save_interval', type=int, default=5, help='save resumable training checkpoint every N epochs; 0 disables interval checkpoints.')
        parser.add_argument('--keep_interval_ckpts', type=int, default=1, help='periodic checkpoints to keep for the current LOSO fold.')
        parser.add_argument('--resume', type=str2bool, default=True, help='resume from latest/check completed subjects in the run directory.')
        parser.add_argument('--cleanup_subject_ckpts', type=str2bool, default=True, help='delete large optimizer checkpoints after a subject finishes.')
        parser.add_argument('--amp', type=str2bool, default=False, help='use mixed precision training on CUDA or Ascend NPU.')

        return parser

    def parse(self):
        parser = self.initialize()
        parser.set_defaults(name=datetime.now().strftime("%y%m%d_%H%M%S"))
        opt = parser.parse_args()

        # set accelerator device before creating output directories.
        opt = setup_device(opt)
        print('device_backend:', opt.device_backend)
        print('device:', opt.device)

        # update checkpoint dir
        if opt.mode == 'train':
            opt.ckpt_dir = os.path.join(opt.ckpt_dir, opt.dataset, opt.model, opt.name)
        if not os.path.exists(opt.ckpt_dir):
            os.makedirs(opt.ckpt_dir)

        if not os.path.exists(opt.results):
            os.makedirs(opt.results)

        # set seed
        if opt.lucky_seed == 0:
            opt.lucky_seed = int(time.time())
        random.seed(a=opt.lucky_seed)
        np.random.seed(seed=opt.lucky_seed)
        torch.manual_seed(opt.lucky_seed)
        if opt.device.type in ('cuda', 'npu'):
            seed_accelerator(opt.device.type, opt.lucky_seed, cudnn_benchmark=opt.cudnn_benchmark)

        # write command to file
        script_dir = opt.ckpt_dir
        with open(os.path.join(os.path.join(script_dir, "run_script.sh")), 'a+') as f:
            f.write("[%5s][%s]python %s\n" % (opt.mode, opt.name, ' '.join(sys.argv)))

        # print and write options file
        msg = ''
        msg += '------------------- [%5s][%s]Options --------------------\n' % (opt.mode, opt.name)
        for k, v in sorted(vars(opt).items()):
            comment = ''
            default_v = parser.get_default(k)
            if v != default_v:
                comment = '\t[default: %s]' % str(default_v)
            msg += '{:>25}: {:<30}{}\n'.format(str(k), str(v), comment)
        msg += '--------------------- [%5s][%s]End ----------------------\n' % (opt.mode, opt.name)
        print(msg)
        with open(os.path.join(os.path.join(script_dir, "opt.txt")), 'a+') as f:
            f.write(msg + '\n\n')

        return opt


if __name__ == '__main__':
    opt = Options().parse()
    print(type(vars(opt)))
    print(vars(opt))
