import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, BN=True):
        super(BasicConv, self).__init__()
        self.norm = BN
        self.BN = nn.BatchNorm2d(in_channel,eps=1e-5,momentum=0.1,affine=True,track_running_stats=True)
        self.conv = nn.Conv2d(in_channel, out_channel, 3, 1)
        self.gelu = nn.GELU()

    def forward(self, x):
        # return self.gelu(self.conv(x))
        if self.norm:
            return self.gelu(self.conv(self.BN(x)))
        else:
            return self.gelu(self.conv(x))

#[20,10]-[6]
#[20,39]-[6,15]
#[100,10]-[46]
class CNNnetwork(nn.Module):
    def __init__(self):
        super(CNNnetwork, self).__init__()
        self.conv2d_1 = BasicConv(1, 32, BN=True)
        self.conv2d_2 = BasicConv(32, 32, BN=True)
        self.conv2d_3 = BasicConv(32, 96, BN=True)
        # self.conv2d_4 = BasicConv(96, 32, BN=True)
        self.dense_1 = nn.Linear(96*6, 256)
        self.dense_2 = nn.Linear(256, 64)
        self.dense_3 = nn.Linear(64, 2)
        self.drop_layer = nn.Dropout(p=0.3)
        self.GELU = nn.GELU()

    def forward(self, x):
        x = x.squeeze().unsqueeze(1)
        x = self.conv2d_1(x)            # [32,18,37]
        x = self.conv2d_2(x)            # [32,16,35]
        x = F.max_pool2d(x, 2, 2)       # [32,8,17]
        x = self.conv2d_3(x)            # [96,6,15]
        # x = self.conv2d_4(x)            # [96,4,13]
        # x = F.max_pool2d(x, 2, 2)       # [32,2,6]
        x = x.view(-1, 96*6)
        x = self.GELU(self.dense_1(x))  # output(2048)
        # x = self.drop_layer(x)
        x = self.GELU(self.dense_2(x))  # output(512)
        # x = self.drop_layer(x)
        x = self.dense_3(x)             # output(2)
        # x = self.drop_layer(x)
        return x