"""課堂版 GPT。每個中文字或標點都是一個 token，另設開頭、結尾、填充和未知字。"""
import torch
from torch import nn
from torch.nn import functional as F

PAD, BOS, EOS, UNK = range(4)
SPECIAL = ["〈填充〉", "〈起點〉", "〈終點〉", "〈未知〉"]
CONTEXT = 48
WIDTH, HEADS, LAYERS = 64, 4, 2

class Alphabet:
    def __init__(self, chars):
        self.tokens = SPECIAL + list(chars)
        self.ids = {c: i for i, c in enumerate(self.tokens)}

    def encode(self, text):
        return [self.ids.get(c, UNK) for c in text]

class Block(nn.Module):
    """每層先看前文，再用前饋網絡處理每個位置的特徵。"""
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.mix = nn.Linear(WIDTH, WIDTH)
        self.ffn = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(),
                                 nn.Linear(4 * WIDTH, WIDTH))

    def forward(self, x):
        batch, length, width = x.shape
        # Q 提出查詢，K 用來計算相關程度，V 提供要整合的內容。
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        def split_heads(t):
            return t.reshape(batch, length, HEADS, width // HEADS).transpose(1, 2)
        # is_causal=True 保證位置 t 看不到 t 之後的答案。
        y = F.scaled_dot_product_attention(split_heads(q), split_heads(k),
                                           split_heads(v), is_causal=True)
        y = y.transpose(1, 2).reshape(batch, length, width)
        x = x + self.mix(y)
        return x + self.ffn(self.norm2(x))

class TinyGPT(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.word = nn.Embedding(size, WIDTH)
        self.position = nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.Sequential(*[Block() for _ in range(LAYERS)])
        self.out = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, size))
        self.apply(self.init_weights)

    @staticmethod
    def init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)

    def forward(self, ids):
        pos = torch.arange(ids.shape[1], device=ids.device)
        x = self.word(ids) + self.position(pos)
        return self.out(self.blocks(x))  # 每個位置對詞表中每個 token 的分數
