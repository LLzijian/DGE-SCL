import argparse
import math
import os
import warnings
from tqdm import tqdm
import time
import hashlib

import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torchsummary import summary
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score, roc_auc_score

from model.SupConCnnNet import SupConCNN
from model.CNN_BN import CNNnetwork
from model.Classifier import Classifier
from utils.load_dataset_big import load_data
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

def train(model, classifier, criterion, optimizer, data_loader, device, epoch):
    setup_seed()
    model.eval()
    classifier.train()
    # model.train()
    

    losses = AverageMeter()
    acc = AverageMeter()
    optimizer.zero_grad()

    data_loader = tqdm(data_loader)
    for step, (x, labels) in enumerate(data_loader):
        bsz = labels.shape[0]
        Pic = torch.zeros(x.shape)
        n = x.shape[2]
        for i in range(Pic.shape[0]):
            Pic[i] = x[i,:,torch.randperm(n)]

        with torch.no_grad():
            features = model.encoder(Pic.to(device))
        output = classifier(features.detach())
        # output = model(x.to(device))
        loss = criterion(output, labels.to(device))
        pred_classes = torch.max(output, dim=1)[1]
        accu_num = torch.eq(pred_classes, labels.to(device)).sum()
        acc.update(accu_num/bsz, bsz)

        losses.update(loss.item(), bsz)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        data_loader.desc = "[train epoch {}] loss: {:.4f}, acc: {:.4f}".format(epoch+1, losses.avg, acc.avg)

    return losses.avg, acc.avg

@torch.no_grad()
def vaildate(model, classifier, criterion, data_loader, device):
    model.eval()
    classifier.eval()
    softmax = torch.nn.Softmax()

    losses = AverageMeter()
    acc = AverageMeter()

    for step, (x, labels) in enumerate(data_loader):
        bsz = labels.shape[0]
        Pic = torch.zeros(x.shape)
        n = x.shape[2]
        for i in range(Pic.shape[0]):
            Pic[i] = x[i,:,torch.randperm(n)]

        pred = classifier(model.encoder(Pic.to(device)))
        pred_classes = torch.max(pred, dim=1)[1]
        accu_num = torch.eq(pred_classes, labels.to(device)).sum()

        loss = criterion(pred, labels.to(device))

        losses.update(loss.item(), bsz)
        acc.update(accu_num/bsz, bsz)

        if step == 0:
            label = labels.cpu()
            score = softmax(pred.cpu())
        else:
            label = torch.cat((label, labels.cpu()), dim=0)
            score = torch.cat((score, softmax(pred.cpu())), dim=0)

    AUC = roc_auc_score(label, score[:,1])
    prediction = torch.max(score, dim=1)[1]
    P = precision_score(label, prediction)
    R = recall_score(label, prediction)
    F = f1_score(label, prediction)
    ACC = accuracy_score(label, prediction)

    if device != torch.device("cpu"):
        torch.cuda.synchronize(device)

    return losses.avg, ACC, R, F, P, AUC

def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    setup_seed()

    # 实例化模型
    model = SupConCNN().to(device)
    # model =  CNNnetwork().to(device)
    classifier = Classifier().to(device)
    criterion = torch.nn.CrossEntropyLoss()

    summary(model, input_size=(args.input_dim, args.node_num), batch_size=args.batch_size)
    summary(classifier, input_size=(args.batch_size, 96))
    
    ckpt = torch.load(args.load_weights, map_location=device)
    state_dict = ckpt['model']
    new_state_dict = {}
    for k, v in state_dict.items():
        k = k.replace("module.", "")
        new_state_dict[k] = v
    model.load_state_dict(new_state_dict)

    # 载入数据，test_1是训练过程中见过的拓扑结构产生的没见过的样本，test_2是没见过的拓扑结构产生的样本
    train_set, val_set, test_1_set, test_2_set = load_data(data_dir+args.data_path+'/', input_dim=args.input_dim,
                                                step=args.step, node_num=args.node_num, balance=args.balance, mode='train', start=args.start)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_1_loader = torch.utils.data.DataLoader(
        test_1_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_2_loader = torch.utils.data.DataLoader(
        test_2_set, batch_size=args.batch_size, shuffle=True, num_workers=0)

    # pg = [p for p in model.parameters() if p.requires_grad]
    pg = [p for p in classifier.parameters() if p.requires_grad]
    optimizer = optim.Adam(pg, lr=args.lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=args.weight_decay)

    # Scheduler https://arxiv.org/pdf/1812.01187.pdf
    def lf(x): return (0.9*x/args.warm_up+0.1) if x < args.warm_up else ((1+math.cos((x-args.warm_up)*math.pi/(args.epochs-args.warm_up)))/2)*(1-args.lrf)+args.lrf  # cosine
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)

    ######################################## Training Part ###############################################
    print('########### Training #############')

    for epoch in range(args.epochs):
        train_loss, train_acc = train(model=model,
                                    classifier=classifier,
                                    criterion=criterion,
                                    optimizer=optimizer,
                                    data_loader=train_loader,
                                    device=device,
                                    epoch=epoch)

        scheduler.step()

        loss, acc, r, f, p, auc = vaildate(model=model,
                                           classifier=classifier,
                                           criterion=criterion,
                                           data_loader=val_loader,
                                           device=device)
        
        print("[valid epoch {}] loss: {:.4f}, acc: {:.4f}".format(
                epoch+1, loss, acc))

        if epoch % 10 == 9:
            save_file = os.path.join(
                './weights', '{code}_mlp_epoch_{epoch}.pth'.format(code=args.task_code, epoch=epoch+1))
            save_model(classifier, optimizer, args, epoch, save_file)

            loss, acc, r, f, p, auc = vaildate(model=model,
                                                classifier=classifier,
                                                criterion=criterion,
                                                data_loader=test_1_loader,
                                                device=device)
            print("[Test with Seen Topology] ACC: {:.4f}, Precision: {:.4f}, Recall: {:.4f}, F1_score: {:.4f}, AUC: {:.4f}".format(
                acc, p, r, f, auc))
            loss, acc, r, f, p, auc = vaildate(model=model,
                                            classifier=classifier,
                                            criterion=criterion,
                                            data_loader=test_2_loader,
                                            device=device)
            print("[Test with Unseen Topology] ACC: {:.4f}, Precision: {:.4f}, Recall: {:.4f}, F1_score: {:.4f}, AUC: {:.4f}".format(
                acc, p, r, f, auc))


if __name__ == '__main__':
    task_code = generate_task_code_from_timestamp()
    parser = argparse.ArgumentParser()
    parser.add_argument('--task_code', type=str, default=task_code)
    parser.add_argument('--input_dim', type=int, default=100)
    parser.add_argument('--step', type=int, default=1)
    parser.add_argument('--node_num', type=int, default=39)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.00005)
    parser.add_argument('--lrf', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--data_path', type=str)
    parser.add_argument('--balance', type=int, default=0)
    parser.add_argument('--warm_up', type=int, default=10)

    parser.add_argument('--load_weights', type=str, default='', help='initial weights path')
    # 不要改该参数，系统会自动分配
    parser.add_argument('--device', default='cuda', help='device id (i.e. 0 or 0,1 or cpu)')
    args = parser.parse_args()
    print(args)
    main(args)
