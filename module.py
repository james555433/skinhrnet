import torch
from torch import nn


class TimeDistributed(nn.Module):
    def __init__(self, layer, time_steps):
        super().__init__()
        self.layers = nn.ModuleList([layer for _ in range(time_steps)])

    def forward(self, x):
        _, time_steps, _, _, _ = x.size()
        outputs = []
        for index in range(time_steps):
            outputs.append(self.layers[index](x[:, index]).unsqueeze(1))
        return torch.cat(outputs, dim=1)
