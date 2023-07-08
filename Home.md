Welcome to the 1BTokensLLM wiki!


Here my first experimental code of LongNet:

`import torch
import torch.nn as nn
from tqdm import tqdm

class CrossBar(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.crossbar_linear = nn.Linear(self.dim, self.dim * self.heads)
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, input):
        # reshaping input and scaling
        input = self.crossbar_linear(input).reshape(*input.shape[:-1], self.heads, -1)
        return self.scale * torch.gelu(input)


class DilatedMHAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, dilation_rates=[1]):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.dilation_rates = dilation_rates
        self.crossbars = nn.ModuleList([CrossBar(dim, num_heads) for _ in dilation_rates])

    def forward(self, x):
        # mapping tensor to each crossbar's dimension
        q, k, v = map(lambda t: t.view(*t.shape[:-1], self.num_heads, -1), (self.q(x), self.k(x), self.v(x)))

        # forwarding to each crossbar and outputting
        outputs = [crossbar((q * k).mean(dim=-1)) for crossbar, q, k in zip(self.crossbars, q.chunk(len(self.crossbars), dim=-2), k.chunk(len(self.crossbars), dim=-2))]
        return sum(outputs) / len(outputs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class LongNet(nn.Module):
    def __init__(self, dim, depth, heads, mlp_dim, num_classes, dilation_rates=None):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(dim),
                DilatedMHAttention(dim, heads, dilation_rates=[dilation_rates[i]]),
                nn.LayerNorm(dim),
                FeedForward(dim, mlp_dim),
                ) 
            for i in range(depth)
        ])
        self.classifier = nn.Linear(dim, num_classes)

    def forward(self, x):
        try:
            for block in tqdm(self.blocks, desc='Progress:', bar_format='{l_bar}{bar} | {n_fmt}/{total_fmt}', ascii=False, dynamic_ncols=True):
                x = block(x) + x
            x = x.mean(dim=1)
            return self.classifier(x)
        except Exception as e:
            with open("errors.txt", "a", encoding="utf-8") as f:
                f.write(str(e) + "\n")
            print("Error occurred! Please check errors.txt file for details.")`
