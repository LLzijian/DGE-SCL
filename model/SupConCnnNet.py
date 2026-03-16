import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, BN=True):
        super(BasicConv, self).__init__()
        self.norm = BN
        self.BN = nn.BatchNorm2d(in_channel,eps=1e-5,momentum=0.1,affine=True,track_running_stats=True)
        self.conv = nn.Conv2d(in_channel, out_channel, (3, 3), 1)
        self.gelu = nn.GELU()

    def forward(self, x):
        if self.norm:
            return self.gelu(self.conv(self.BN(x)))
        else:
            return self.gelu(self.conv(x))

#[20,10]-[6]
#[20,39]-[6,15]
#[100,10]-[46]
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv2d_1 = BasicConv(1, 32, BN=True)
        self.conv2d_2 = BasicConv(32, 32, BN=True)
        self.conv2d_3 = BasicConv(32, 96, BN=True)
        self.GELU = nn.GELU()

    def forward(self, x):
        print(x.shape)
        # x = x.unsqueeze(1)
        # x = x.squeeze().unsqueeze(1)
        x = self.conv2d_1(x)            # [32,18,37]
        x = self.conv2d_2(x)            # [32,16,35]
        x = F.max_pool2d(x, 2, 2)       # [32,8,17]
        x = self.conv2d_3(x)            # [96,6,15]
        x = x.view(-1, 96)
        return x


class SupConCNN(nn.Module):
    def __init__(self, feat_dim=64):
        super(SupConCNN, self).__init__()
        self.encoder = CNN()
        self.GELU = nn.GELU()
        self.head = nn.Sequential(
            nn.Linear(96, 256),
            nn.GELU(),
            nn.Linear(256, feat_dim)
        )

    def forward(self, x):
        feat = self.encoder(x)
        feat = F.normalize(self.head(feat), dim=1)
        return feat