from __future__ import print_function

import math
import numpy as np
import torch
import torch.optim as optim
import matplotlib.pyplot as plt


class TwoCropTransform:
    """Create two crops of the same image"""
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, x):
        return [self.transform(x), self.transform(x)]


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def adjust_learning_rate(args, optimizer, epoch):
    lr = args.learning_rate
    if args.cosine:
        eta_min = lr * (args.lr_decay_rate ** 3)
        lr = eta_min + (lr - eta_min) * (
                1 + math.cos(math.pi * epoch / args.epochs)) / 2
    else:
        steps = np.sum(epoch > np.asarray(args.lr_decay_epochs))
        if steps > 0:
            lr = lr * (args.lr_decay_rate ** steps)

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def warmup_learning_rate(args, epoch, batch_id, total_batches, optimizer):
    if args.warm and epoch <= args.warm_epochs:
        p = (batch_id + (epoch - 1) * total_batches) / \
            (args.warm_epochs * total_batches)
        lr = args.warmup_from + p * (args.warmup_to - args.warmup_from)

        for param_group in optimizer.param_groups:
            param_group['lr'] = lr


def set_optimizer(opt, model):
    optimizer = optim.SGD(model.parameters(),
                          lr=opt.learning_rate,
                          momentum=opt.momentum,
                          weight_decay=opt.weight_decay)
    return optimizer


def save_model(model, optimizer, opt, epoch, save_file):
    print('==> Saving...')
    state = {
        'opt': opt,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
    }
    torch.save(state, save_file)
    del state

def plot_xy(scores, labels):
    plt.rcParams['font.sans-serif'] = ['SimSun'] # 中文字体设置为宋体
    plt.rcParams['font.size'] = 15 # 字体大小设置为5
    plt.rcParams['axes.unicode_minus'] = False # 用来正常显示负号

    # 对于英文
    plt.rcParams['font.serif'] = ['Times New Roman'] # 英文字体设置为Times New Roman
    fig, ax = plt.subplots()

    # 设置y的范围
    ax.set_ylim(0, 1)

    # 去掉横坐标上的标尺
    ax.xaxis.set_ticks([])

    # # 按照label排序
    # sort_indices = np.argsort(labels)
    # scores = scores[sort_indices]
    # labels = labels[sort_indices]

    # # 在标签为1的数据中随机选择500个
    # indices_1 = np.where(labels == 1)[0]
    # indices_1_selected = np.random.choice(indices_1, 491, replace=False)

    # # 选择所有标签为0的数据
    # indices_0 = np.where(labels == 0)[0]

    # # 合并选中的数据
    # selected_indices = np.concatenate([indices_0, indices_1_selected])
    # scores = scores[selected_indices]
    # labels = labels[selected_indices]

    data = list(zip(scores, labels))

    for i, (y, label) in enumerate(data):
        if label == 0:
            ax.plot(i, y, 'ro', markersize=5)  # 红色的点
        else:
            ax.plot(i, y, 'bv', markersize=5)  # 蓝色的点

    # 生成y=0.5的数据
    x = np.linspace(0, len(data), 100)  # 修改这里，使得填充颜色的范围与数据的长度相匹配
    y = [0.5] * 100

    # 绘制y=0.5的线
    ax.plot(x, y, color='black')

    # 填充两个区域的颜色
    ax.fill_between(x, y, 1, color='lightblue', alpha=0.5)  # 上部分浅蓝色
    ax.fill_between(x, y, 0, color='lightcoral', alpha=0.5)  # 下部分浅红色

    # 显示图形
    plt.show()
