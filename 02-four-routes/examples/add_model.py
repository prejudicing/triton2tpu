"""三条 PyTorch 路线共用的最小模型。"""

import torch


class AddModel(torch.nn.Module):
    def forward(self, x, y):
        return x + y
