import torch.nn as nn
import torch.nn.functional as F

class Classifier(nn.Module):
    def __init__(self):
        super(Classifier, self).__init__()
        self.dense_1 = nn.Linear(96, 512)
        self.dense_2 = nn.Linear(512, 128)
        self.dense_3 = nn.Linear(128, 2)
        self.GELU = nn.GELU()

    def forward(self, x):
        x = self.GELU(self.dense_1(x))                  # output(2048)
        x = self.GELU(self.dense_2(x))                  # output(512)
        x = self.dense_3(x)                             # output(2)
        return x