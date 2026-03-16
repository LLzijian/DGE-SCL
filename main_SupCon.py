import argparse
import copy
import math
import os
import time
import warnings
from tqdm import tqdm
import time
import hashlib

import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torchsummary import summary

from model.SupConCnnNet import SupConCNN
from utils.load_dataset_big import load_data
from utils.losses import SupConLoss
from utils.utils import AverageMeter, save_model

warnings.filterwarnings("ignore")

data_dir = '/public/home/LLLzijian/swingData/data_set/'

# 设置随机数种子
def setup_seed(seed=0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    #  np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

def generate_task_code_from_timestamp():
    timestamp = str(time.time())
    task_code = hashlib.md5(timestamp.encode()).hexdigest()[:5]
    while True:
        filepath = os.path.join('./weights', '{code}_ckpt_epoch_10.pth'.format(code=task_code))
        if os.path.exists(filepath) is False:
            break
    return task_code

def train_supcon(model, criterion, optimizer, data_loader, device, epoch):
    setup_seed()
    model.train()

    losses = AverageMeter()
    optimizer.zero_grad()

    data_loader = tqdm(data_loader)
    for step, (x, labels) in enumerate(data_loader):
        bsz = labels.shape[0]   # Batch Size
        Pic_1 = torch.zeros(x.shape)
        Pic_2 = torch.zeros(x.shape)
        n = x.shape[2]
        for i in range(bsz):
            Pic_1[i] = x[i,:,torch.randperm(n)]
            Pic_2[i] = x[i,:,torch.randperm(n)]
        if torch.isnan(Pic_1).int().sum() != 0:
            continue

        Pic = torch.cat([Pic_2, Pic_1], dim=0)
        features = model(Pic.to(device))
        f1, f2 = torch.split(features, [bsz, bsz], dim=0)
        features = torch.cat([f1.unsqueeze(1), f2.unsqueeze(1)], dim=1)
        loss = criterion(features, labels.to(device))
        loss.backward()

        losses.update(loss.item(), bsz)

        optimizer.step()
        optimizer.zero_grad()

        data_loader.desc = "[train epoch {}] loss: {:.4f}".format(epoch+1, losses.avg)

    return losses.avg

def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    setup_seed()

    # 实例化模型
    model = SupConCNN().to(device)
    criterion = SupConLoss(temperature=args.temp)
    # criterion = torch.nn.CrossEntropyLoss()
    summary(model, input_size=(args.input_dim, args.node_num), batch_size=args.batch_size)

    # ckpt = torch.load('./weights/a3880_ckpt_epoch_150.pth', map_location=device)
    # state_dict = ckpt['model']
    # new_state_dict = {}
    # for k, v in state_dict.items():
    #     k = k.replace("module.", "")
    #     new_state_dict[k] = v
    # model.load_state_dict(new_state_dict)

    if os.path.exists("./weights") is False:
        os.makedirs("./weights")

    train_set, _, _, _ = load_data(data_dir+args.data_path+'/', input_dim=args.input_dim,
                                                step=args.step, node_num=args.node_num, balance=args.balance, mode='train', start=args.start)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)

    pg = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(pg, lr=args.lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=args.weight_decay)

    # Scheduler https://arxiv.org/pdf/1812.01187.pdf
    def lf(x): return (0.9*x/args.warm_up+0.1) if x < args.warm_up else ((1+math.cos((x-args.warm_up)*math.pi/(args.epochs-args.warm_up)))/2)*(1-args.lrf)+args.lrf  # cosine
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)

    ######################################## Training Part ###############################################
    print('########### Training #############')

    for epoch in range(args.epochs):
        train_loss = train_supcon(model=model,
                                    criterion=criterion,
                                    optimizer=optimizer,
                                    data_loader=train_loader,
                                    device=device,
                                    epoch=epoch)

        scheduler.step()

        if epoch % 10 == 9:
            save_file = os.path.join(
                './weights', '{code}_ckpt_epoch_{epoch}.pth'.format(code=args.task_code, epoch=epoch+1))
            save_model(model, optimizer, args, epoch, save_file)
    print(args.task_code)


if __name__ == '__main__':
    task_code = generate_task_code_from_timestamp()
    parser = argparse.ArgumentParser()
    parser.add_argument('--task_code', type=str, default=task_code)
    parser.add_argument('--model', type=str)
    parser.add_argument('--input_dim', type=int, default=100)
    parser.add_argument('--step', type=int, default=1)
    parser.add_argument('--node_num', type=int, default=39)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.00005)
    parser.add_argument('--temp', type=float, default=0.07)
    parser.add_argument('--lrf', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--warm_up', type=int, default=10)
    parser.add_argument('--data_path', type=str)
    parser.add_argument('--balance', type=int, default=0)

    # 不要改该参数，系统会自动分配
    parser.add_argument('--device', default='cuda', help='device id (i.e. 0 or 0,1 or cpu)')
    args = parser.parse_args()
    print(args)
    main(args)
