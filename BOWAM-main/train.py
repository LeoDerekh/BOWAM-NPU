import ast
import csv
import glob
import os
import re
import subprocess
import threading
import time
from os.path import join

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score
from models.model_utils import get_model
from options import Options
from utils import calculate_metrics, train_one_epoch, evaluate, save_info_append, load_me_data, recognition_evaluation, get_optimizer, \
    get_scheduler
from device_utils import create_grad_scaler


class DeviceMonitor:
    def __init__(self, opt):
        self.opt = opt
        self.backend = opt.device.type
        self.device_ids = getattr(opt, 'device_ids', getattr(opt, 'gpu_ids', []))
        self.enabled = bool(getattr(opt, 'monitor_gpu', True)) and self.backend in ('cuda', 'npu') and len(self.device_ids) > 0
        self.interval = float(getattr(opt, 'monitor_interval', 5.0))
        self.stop_event = threading.Event()
        self.thread = None
        self.samples = []
        self.path = join(opt.ckpt_dir, '{}_monitor.csv'.format(self.backend))

    def __enter__(self):
        if not self.enabled:
            return self
        os.makedirs(self.opt.ckpt_dir, exist_ok=True)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=self.interval + 1)
        util_values = [s['util'] for s in self.samples if s.get('util') is not None]
        mem_values = [s['mem_used'] for s in self.samples if s.get('mem_used') is not None]
        if util_values:
            avg_util = sum(util_values) / len(util_values)
            avg_mem = sum(mem_values) / len(mem_values) if mem_values else 0
            peak_mem = max(mem_values) if mem_values else 0
            print('[Device Monitor] backend: {}, samples: {}, avg_util: {:.1f}%, avg_mem: {:.0f} MiB, peak_mem: {:.0f} MiB, log: {}'.format(
                self.backend, len(util_values), avg_util, avg_mem, peak_mem, self.path))
            if avg_util < 35:
                print('[Device Monitor][WARN] accelerator utilization is low; increase --batch_size/--n_workers or inspect data loading.')

    def _run(self):
        fields = ['timestamp', 'backend', 'device', 'util', 'mem_used', 'mem_total', 'power', 'temp']
        first_write = not os.path.exists(self.path)
        with open(self.path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if first_write:
                writer.writeheader()
            while not self.stop_event.is_set():
                sample = self._sample()
                if sample is not None:
                    writer.writerow(sample)
                    f.flush()
                    self.samples.append(sample)
                self.stop_event.wait(self.interval)

    def _sample(self):
        if self.backend == 'cuda':
            return self._sample_cuda()
        if self.backend == 'npu':
            return self._sample_npu()
        return None

    def _sample_cuda(self):
        try:
            out = subprocess.check_output([
                'nvidia-smi',
                '--query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu',
                '--format=csv,noheader,nounits'
            ], stderr=subprocess.DEVNULL, text=True)
        except Exception:
            return None
        rows = [r.strip() for r in out.splitlines() if r.strip()]
        if not rows:
            return None
        parts = [p.strip() for p in rows[0].split(',')]
        if len(parts) < 6:
            return None
        return {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'backend': 'cuda',
            'device': int(parts[0]),
            'util': float(parts[1]),
            'mem_used': float(parts[2]),
            'mem_total': float(parts[3]),
            'power': float(parts[4]),
            'temp': float(parts[5]),
        }

    def _sample_npu(self):
        device_id = self.device_ids[0]
        try:
            out = subprocess.check_output([
                'npu-smi', 'info', '-t', 'usages', '-i', str(device_id), '-c', '0'
            ], stderr=subprocess.DEVNULL, text=True)
        except Exception:
            return None
        metrics = self._parse_npu_usage(out)
        if not metrics:
            return None
        util = metrics.get('Aicore Usage Rate')
        mem_total = metrics.get('Memory Capacity')
        mem_rate = metrics.get('Memory Usage Rate')
        mem_used = None
        if mem_total is not None and mem_rate is not None:
            mem_used = mem_total * mem_rate / 100.0
        return {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'backend': 'npu',
            'device': device_id,
            'util': util,
            'mem_used': mem_used,
            'mem_total': mem_total,
            'power': metrics.get('Power'),
            'temp': metrics.get('Temperature'),
        }

    @staticmethod
    def _parse_npu_usage(output):
        metrics = {}
        for line in output.splitlines():
            if ':' not in line:
                continue
            key, value = line.split(':', 1)
            key = key.strip()
            value = value.strip()
            match = re.search(r'-?\d+(?:\.\d+)?', value)
            if match is None:
                continue
            number = float(match.group(0))
            normalized = key.split('(')[0].strip()
            metrics[normalized] = number
        return metrics

def _subject_latest_path(opt, subject_out_idx):
    return join(opt.ckpt_dir, 'latest_sub_{:02d}.pth'.format(subject_out_idx))


def _subject_periodic_pattern(opt, subject_out_idx):
    return join(opt.ckpt_dir, 'periodic_sub_{:02d}_epoch_*.pth'.format(subject_out_idx))


def _save_training_checkpoint(opt, subject_out_idx, epoch, model, optimizer, scheduler, scaler,
                              train_loss_bank, best_state):
    if not getattr(opt, 'save_ckpt', True):
        return
    os.makedirs(opt.ckpt_dir, exist_ok=True)
    state = {
        'subject_out_idx': subject_out_idx,
        'epoch': epoch,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'scaler': scaler.state_dict() if scaler is not None else None,
        'train_loss_bank': train_loss_bank,
        'best_state': best_state,
    }
    latest_path = _subject_latest_path(opt, subject_out_idx)
    torch.save(state, latest_path)

    periodic_path = join(opt.ckpt_dir, 'periodic_sub_{:02d}_epoch_{:04d}.pth'.format(subject_out_idx, epoch))
    torch.save(state, periodic_path)
    _prune_periodic_checkpoints(opt, subject_out_idx)
    print('[Checkpoint] subject: {}, epoch: {}, latest: {}'.format(subject_out_idx, epoch, latest_path))


def _prune_periodic_checkpoints(opt, subject_out_idx):
    keep = max(int(getattr(opt, 'keep_interval_ckpts', 1)), 0)
    paths = sorted(glob.glob(_subject_periodic_pattern(opt, subject_out_idx)), key=os.path.getmtime, reverse=True)
    for stale_path in paths[keep:]:
        try:
            os.remove(stale_path)
            print('[Checkpoint] removed stale checkpoint:', stale_path)
        except OSError as exc:
            print('[Checkpoint][WARN] failed to remove {}: {}'.format(stale_path, exc))


def _cleanup_subject_resume_checkpoints(opt, subject_out_idx):
    paths = [_subject_latest_path(opt, subject_out_idx)] + glob.glob(_subject_periodic_pattern(opt, subject_out_idx))
    for ckpt_path in paths:
        if os.path.exists(ckpt_path):
            try:
                os.remove(ckpt_path)
                print('[Checkpoint] cleaned resume checkpoint:', ckpt_path)
            except OSError as exc:
                print('[Checkpoint][WARN] failed to clean {}: {}'.format(ckpt_path, exc))


def _load_completed_subjects(opt):
    info_path = join(opt.ckpt_dir, 'best_info.csv')
    completed = {}
    if not os.path.exists(info_path):
        return completed
    with open(info_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                sub_val = int(row['sub_val'])
                targets = ast.literal_eval(row['best_targets_total'])
                preds = ast.literal_eval(row['best_pred_targets_total'])
            except Exception as exc:
                print('[Resume][WARN] skipped malformed best_info row: {}'.format(exc))
                continue
            completed[sub_val] = {'targets': targets, 'preds': preds, 'row': row}
    return completed


def train(opt, subject_out_idx):
    train_loader, val_loader = load_me_data(opt, subject_out_idx=subject_out_idx)

    model = get_model(opt)

    criterionCE = torch.nn.CrossEntropyLoss().to(opt.device)

    pg = [p for p in model.parameters() if p.requires_grad]
    # optimizer = get_optimizer(opt, pg)
    if opt.model == "mymodel2":
        optimizer = torch.optim.AdamW([
                        {'params': model.module.dgm.parameters(),'lr': 0.002},
                        {'params': model.module.main_branch.parameters(), 'lr': opt.lr}], betas=(0.9, 0.999), weight_decay=opt.weight_decay)
    else:
        optimizer = get_optimizer(opt, pg)
    scheduler = get_scheduler(opt, optimizer)
    scaler = create_grad_scaler(opt.device.type, getattr(opt, 'amp', False))

    train_loss_bank = []
    best_cor = -1
    best_total = -1
    best_acc = -1
    best_uf1 = -1
    best_epoch = 0
    best_targets_total = []
    best_pred_targets_total = []
    strat_time = time.strftime("%Y-%m-%d %H:%M:%S")
    start_epoch = 1

    latest_path = _subject_latest_path(opt, subject_out_idx)
    if getattr(opt, 'resume', False) and os.path.exists(latest_path):
        checkpoint = torch.load(latest_path, map_location=opt.device)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        if scaler is not None and checkpoint.get('scaler') is not None:
            scaler.load_state_dict(checkpoint['scaler'])
        train_loss_bank = checkpoint.get('train_loss_bank', [])
        best_state = checkpoint.get('best_state', {})
        best_cor = best_state.get('best_cor', best_cor)
        best_total = best_state.get('best_total', best_total)
        best_acc = best_state.get('best_acc', best_acc)
        best_uf1 = best_state.get('best_uf1', best_uf1)
        best_epoch = best_state.get('best_epoch', best_epoch)
        best_targets_total = best_state.get('best_targets_total', best_targets_total)
        best_pred_targets_total = best_state.get('best_pred_targets_total', best_pred_targets_total)
        start_epoch = int(checkpoint.get('epoch', 0)) + 1
        print('[Resume] subject: {}, checkpoint epoch: {}, next epoch: {}, best_uf1: {:.4f}, best_acc: {:.2f}'.format(
            subject_out_idx, checkpoint.get('epoch', 0), start_epoch, best_uf1, best_acc))

    for epoch in range(start_epoch, opt.epochs + 1):
        # train
        epoch_start = time.time()
        train_loss = train_one_epoch(opt=opt,
                                     model=model,
                                     criterion=criterionCE,
                                     optimizer=optimizer,
                                     data_loader=train_loader,
                                     device=opt.device,
                                     epoch=epoch,
                                     scaler=scaler)
        train_loss_bank.append(train_loss)

        scheduler.step()


        # validate
        cor, total, acc, uf1, targets_total, pred_targets_total, val_loss = evaluate(opt=opt,
                                                                                     model=model,
                                                                                     criterion=criterionCE,
                                                                                     data_loader=val_loader,
                                                                                     device=opt.device,
                                                                                     epoch=epoch)

        # save checkpoint if needed
        # is_best = uf1 >= best_uf1
        # best_uf1 = max(uf1, best_uf1)
        # if is_best:
        #     is_best = acc > best_acc
        #     best_acc = max(acc, best_acc)
        # if is_best:
        #     best_epoch = epoch
        #     best_targets_total = targets_total
        #     best_pred_targets_total = pred_targets_total
        #     best_cor = cor
        #     best_total = total
        #     # save_ckpt()
        #     torch.save(model.state_dict(), join(opt.ckpt_dir, "best_model_{}.pth".format(subject_out_idx)))
        #     print('!' * 100, "model saved")


        # method2
        epoch_time = time.time() - epoch_start
        train_samples_per_sec = len(train_loader.dataset) / max(epoch_time, 1e-6)
        print('[Speed] subject: {}, epoch: {}, time: {:.2f}s, train_samples/s: {:.2f}'.format(
            subject_out_idx, epoch, epoch_time, train_samples_per_sec))

        if uf1 > best_uf1:
            best_uf1 = uf1
            best_acc = acc
            best_epoch = epoch
            best_targets_total = targets_total
            best_pred_targets_total = pred_targets_total
            best_cor = cor
            best_total = total
            if getattr(opt, 'save_ckpt', True):
                torch.save(model.state_dict(), join(opt.ckpt_dir, "best_model_{}.pth".format(subject_out_idx)))
                print('!' * 100, "model saved")

        interval = int(getattr(opt, 'save_interval', 0))
        should_save_progress = interval > 0 and (epoch % interval == 0 or epoch == opt.epochs)
        if should_save_progress:
            best_state = {
                'best_cor': best_cor,
                'best_total': best_total,
                'best_acc': best_acc,
                'best_uf1': best_uf1,
                'best_epoch': best_epoch,
                'best_targets_total': best_targets_total,
                'best_pred_targets_total': best_pred_targets_total,
            }
            _save_training_checkpoint(opt, subject_out_idx, epoch, model, optimizer, scheduler, scaler,
                                      train_loss_bank, best_state)

        if best_acc == 100:
            break
    print('best_targets_total     :', best_targets_total)
    print('best_pred_targets_total:', best_pred_targets_total)

    end_time = time.strftime("%Y-%m-%d %H:%M:%S")
    best_info = {'sub_val': opt.sub_val, 'best_epoch': best_epoch,
                 'best_cor': best_cor, 'best_total': best_total,
                 'best_acc': best_acc, 'best_uf1': best_uf1,
                 'best_targets_total': str(best_targets_total),
                 'best_pred_targets_total': str(best_pred_targets_total),
                 'strat_time': strat_time, 'end_time': end_time,
                 'path': join(opt.ckpt_dir,
                              opt.model + '_' + opt.dataset + '_sub' + str(opt.sub_val).zfill(2) + '.pth')}
    best_info_path = os.path.join(opt.ckpt_dir, "best_info.csv")
    save_info_append(best_info_path, best_info)
    if getattr(opt, 'cleanup_subject_ckpts', True):
        _cleanup_subject_resume_checkpoints(opt, subject_out_idx)
    print('best_epoch:', best_epoch, 'best_acc:', best_acc, 'best_uf1:', best_uf1)

    return best_targets_total, best_pred_targets_total


def train_loso(opt):
    strat_time = time.strftime("%Y-%m-%d %H:%M:%S")
    df = pd.read_csv(opt.data_apex_frame_path)
    subject_list = list(df['data_sub'].unique())
    subject_num = len(subject_list)
    pred_targets_total_loso = []
    targets_total_loso = []
    subject_indices = list(range(subject_num))

    raw_indices = getattr(opt, 'loso_subject_indices', '')
    if raw_indices:
        subject_indices = [int(x.strip()) for x in raw_indices.split(',') if x.strip()]
    else:
        stride = int(getattr(opt, 'loso_subject_stride', 0))
        if stride and stride > 1:
            offset = int(getattr(opt, 'loso_subject_offset', 0))
            subject_indices = list(range(offset, subject_num, stride))

    max_subjects = getattr(opt, 'max_loso_subjects', 0)
    if max_subjects and max_subjects > 0:
        subject_indices = subject_indices[:max_subjects]
    subject_indices = [i for i in subject_indices if 0 <= i < subject_num]
    print('[LOSO] selected subject indices:', subject_indices)
    print('[LOSO] selected subject names:', [subject_list[i] for i in subject_indices])

    completed_subjects = _load_completed_subjects(opt) if getattr(opt, 'resume', False) else {}
    for i in subject_indices:
        opt.sub_val = i
        if i in completed_subjects:
            best_targets_total = completed_subjects[i]['targets']
            best_pred_targets_total = completed_subjects[i]['preds']
            print('[Resume] subject {} already completed; skipping training.'.format(i))
        else:
            best_targets_total, best_pred_targets_total = train(opt, i)
        print('Best Predicted    :', best_pred_targets_total)
        print('Best Ground Truth :', best_targets_total)
        print('Evaluation until this subject: ')
        targets_total_loso += best_targets_total
        pred_targets_total_loso += best_pred_targets_total

        uf1 = f1_score(targets_total_loso, pred_targets_total_loso, average='macro')
        uar = recall_score(targets_total_loso, pred_targets_total_loso, average='macro')
        print('UF1: {:.4f}, UAR: {:.4f}'.format(uf1, uar))
        UF1, UAR, ACC, class_accuracies = calculate_metrics(targets_total_loso, pred_targets_total_loso, opt.num_classes)
        print('UF1: {:.4f}, UAR: {:.4f}, ACC: {:.4f}, class_accuracies: {}'.format(UF1, UAR, ACC, class_accuracies))

    end_time = time.strftime("%Y-%m-%d %H:%M:%S")

    print('targets_total_loso:      ', targets_total_loso)
    print('pred_targets_total_loso: ', pred_targets_total_loso)
    y_true = targets_total_loso
    y_pred = pred_targets_total_loso
    cor = accuracy_score(y_true, y_pred, normalize=False)
    total = len(y_true)
    acc = accuracy_score(y_true, y_pred) * 100
    uf1 = f1_score(y_true, y_pred, average='macro')
    uar = recall_score(y_true, y_pred, average='macro')
    model = opt.model
    dataset = opt.dataset
    num_classes = opt.num_classes
    pretrained = opt.pretrained
    epochs = opt.epochs
    batch_size = opt.batch_size
    lr = opt.lr
    optimizer = opt.optimizer
    lr_policy = opt.lr_policy
    norm = opt.norm
    init_type = opt.init_type
    init_gain = opt.init_gain
    ckpt_dir = opt.ckpt_dir
    device_ids = str(getattr(opt, 'device_ids', opt.gpu_ids))
    lucky_seed = opt.lucky_seed
    data_apex_frame_path = opt.data_apex_frame_path
    data_n_frames_path = opt.data_n_frames_path

    info_dict = {'model': model, 'dataset': dataset, 'num_classes': num_classes,
                 'pretrained': pretrained, 'cor': cor, 'total': total, 'Acc': acc, 'UF1': uf1, 'UAR': uar,
                 'epochs': epochs, 'batch_size': batch_size, 'lr': lr, 'optimizer': optimizer,
                 'lr_policy': lr_policy,
                 'norm': norm, 'init_type': init_type, 'init_gain': init_gain,
                 'ckpt_dir': ckpt_dir, 'device_backend': opt.device.type, 'device_ids': device_ids, 'lucky_seed': lucky_seed,
                 'data_apex_frame_path': data_apex_frame_path,
                 'data_n_frames_path': data_n_frames_path,
                 'strat_time': strat_time,
                 'end_time': end_time}
    info_path = join(opt.ckpt_dir, "result_loso.csv")
    save_info_append(info_path, info_dict)
    result_path = join(opt.results, "result_5.csv")
    save_info_append(result_path, info_dict)

    print('LOSO: Accuracy: {:.0f}/{} ({:.2f}%), UF1: {:.4f}, UAR: {:.4f}'.format(cor, total, acc, uf1, uar))

    print('Final Evaluation: ')
    UF1, UAR, ACC, class_accuracies = calculate_metrics(y_true, y_pred, opt.num_classes)
    print('UF1: {:.4f}, UAR: {:.4f}, ACC: {:.4f}, class_accuracies: {}'.format(UF1, UAR, ACC, class_accuracies))


if __name__ == '__main__':
    opt = Options().parse()
    start_time = time.time()
    with DeviceMonitor(opt):
        if opt.mode == "test":
            best_targets_total, best_pred_targets_total = train(opt, opt.sub_val)
        else:
            train_loso(opt)
    print(f"耗时： {(time.time() - start_time) / 3600 :.2f}小时")
    print('[THE END]')
