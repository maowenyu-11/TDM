import math
import torch
from torch import nn
from torch.nn import functional as F
from Modules import MultiHeadAttention, PositionwiseFeedForward
from utility import extract_axis_1

class SinusoidalPositionEmbeddings(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class Tenc(nn.Module):

    def __init__(self, hidden_size, item_num, state_size, dropout, diffuser_type, device, num_heads=1):
        super(Tenc, self).__init__()
        self.state_size = state_size
        self.hidden_size = hidden_size
        self.item_num = int(item_num)
        self.dropout = nn.Dropout(dropout)
        self.diffuser_type = diffuser_type
        self.device = device
        self.item_embeddings = nn.Embedding(num_embeddings=item_num + 1, embedding_dim=hidden_size)
        nn.init.normal_(self.item_embeddings.weight, 0, 1)
        self.none_embedding = nn.Embedding(num_embeddings=1, embedding_dim=self.hidden_size)
        nn.init.normal_(self.none_embedding.weight, 0, 1)
        self.positional_embeddings = nn.Embedding(num_embeddings=state_size, embedding_dim=hidden_size)
        self.emb_dropout = nn.Dropout(dropout)
        self.ln_1 = nn.LayerNorm(hidden_size)
        self.ln_2 = nn.LayerNorm(hidden_size)
        self.ln_3 = nn.LayerNorm(hidden_size)
        self.mh_attn = MultiHeadAttention(hidden_size, hidden_size, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(hidden_size, hidden_size, dropout)
        self.s_fc = nn.Linear(hidden_size, item_num)
        self.step_mlp = nn.Sequential(SinusoidalPositionEmbeddings(self.hidden_size), nn.Linear(self.hidden_size, self.hidden_size * 2), nn.GELU(), nn.Linear(self.hidden_size * 2, self.hidden_size))
        self.emb_mlp = nn.Sequential(nn.SiLU(), nn.Linear(self.hidden_size, self.hidden_size * 2))
        self.diff_mlp = nn.Sequential(nn.Linear(self.hidden_size * 3, self.hidden_size * 2), nn.GELU(), nn.Linear(self.hidden_size * 2, self.hidden_size))
        if self.diffuser_type == 'mlp1':
            self.diffuser = nn.Sequential(nn.Linear(self.hidden_size * 3, self.hidden_size))
        elif self.diffuser_type == 'mlp2':
            self.diffuser = nn.Sequential(nn.Linear(self.hidden_size * 3, self.hidden_size * 2), nn.GELU(), nn.Linear(self.hidden_size * 2, self.hidden_size))

    def forward(self, x, h, step):
        t = self.step_mlp(step)
        if self.diffuser_type == 'mlp1':
            res = self.diffuser(torch.cat((x, h, t), dim=1))
        elif self.diffuser_type == 'mlp2':
            res = self.diffuser(torch.cat((x, h, t), dim=1))
        return res

    def forward_uncon(self, x, step):
        h = self.none_embedding(torch.tensor([0]).to(self.device))
        h = torch.cat([h.view(1, self.hidden_size)] * x.shape[0], dim=0)
        t = self.step_mlp(step)
        if self.diffuser_type == 'mlp1':
            res = self.diffuser(torch.cat((x, h, t), dim=1))
        elif self.diffuser_type == 'mlp2':
            res = self.diffuser(torch.cat((x, h, t), dim=1))
        return res

    def cacu_x(self, x):
        x = self.item_embeddings(x)
        return x

    def predict(self, states, len_states, diff):
        inputs_emb = self.item_embeddings(states)
        inputs_emb += self.positional_embeddings(torch.arange(self.state_size).to(self.device))
        seq = self.emb_dropout(inputs_emb)
        mask = torch.ne(states, self.item_num).float().unsqueeze(-1).to(self.device)
        seq *= mask
        seq_normalized = self.ln_1(seq)
        mh_attn_out = self.mh_attn(seq_normalized, seq)
        ff_out = self.feed_forward(self.ln_2(mh_attn_out))
        ff_out *= mask
        ff_out = self.ln_3(ff_out)
        state_hidden = extract_axis_1(ff_out, len_states - 1)
        h = state_hidden.squeeze(1)
        x = diff.sample(self.forward, self.forward_uncon, h)
        test_item_emb = self.item_embeddings.weight
        scores = torch.matmul(x, test_item_emb.transpose(0, 1))
        return scores
