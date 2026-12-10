import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class Chomp1d(nn.Module):
    """
    extra dimension will be added by padding, remove it
    """

    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :, :-self.chomp_size].contiguous()

class TemporalConvNet(nn.Module):
    def __init__(self, features, kernel_size=2, dropout=0.2, levels=1):
        super(TemporalConvNet, self).__init__()

        layers = []
        for i in range(levels):
            dilation_size = 2 ** i
            padding = (kernel_size - 1) * dilation_size
            self.conv = nn.Conv2d(features, features, (1, kernel_size), dilation=(1, dilation_size),
                                  padding=(0, padding))
            self.chomp = Chomp1d(padding)
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(dropout)

            layers += [nn.Sequential(self.conv, self.chomp, self.relu, self.dropout)]
        self.tcn = nn.Sequential(*layers)

    def forward(self, xh):
        xh = self.tcn(xh)
        return xh

class nconv(nn.Module):
    def __init__(self):
        super(nconv, self).__init__()

    def forward(self, x, A, dims):
        if dims == 2:
            x = torch.einsum('ncvl,vw->ncwl', (x, A))
        elif dims == 3:
            x = torch.einsum('ncvl,nvw->ncwl', (x, A))
        else:
            raise NotImplementedError('DFDGCN not implemented for A of dimension ' + str(dims))
        return x.contiguous()

class linear(nn.Module):
    def __init__(self, c_in, c_out):
        super(linear, self).__init__()
        self.mlp = torch.nn.Conv2d(c_in, c_out, kernel_size=(1, 1), padding=(0, 0), stride=(1, 1), bias=True)

    def forward(self, x):
        return self.mlp(x)
class pgcn(nn.Module):
    """Graph convolution network."""

    def __init__(self, c_in, c_out, dropout, support_len=3, order=2):
        super(pgcn, self).__init__()
        self.nconv = nconv()

        self.c_in = c_in
        c_in = (order * support_len + 1) * self.c_in
        self.mlp = linear(c_in, c_out)
        self.dropout = dropout
        self.order = order

    def forward(self, x, support):

        out = [x]
        for a in support:
            x1 = self.nconv(x, a.to(x.device), a.dim())
            out.append(x1)

            for k in range(2, self.order + 1):
                x2 = self.nconv(x1, a.to(x1.device), a.dim())
                out.append(x2)
                x1 = x2
        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        h = F.dropout(h, self.dropout, training=self.training)
        return h

class TCNAndPivGCN(nn.Module):
    def __init__(self, num_nodes, seq_len, pred_len, embed_size, hidden_size, fc_hidden_size,supports,graphwave,topk):
        super(TCNAndPivGCN, self).__init__()
        self.scale = 0.02
        self.num_nodes = num_nodes
        self.seq_length = seq_len
        self.supports = supports

        self.embeddings = nn.Parameter(torch.randn(1, embed_size))

        self.temporal_conv1 = TemporalConvNet(embed_size, kernel_size=2, dropout=0.2, levels=1)
        self.pgconv = pgcn(embed_size,embed_size,0.1,2,2)
        self.fc = nn.Sequential(
            nn.Linear(seq_len * embed_size, fc_hidden_size),
            nn.LeakyReLU(),
            nn.Linear(fc_hidden_size, pred_len)
        )
        self.s = nn.Parameter(torch.Tensor([1.0]))
        eigvalue = torch.from_numpy(graphwave[0].astype(np.float32))
        self.eigvalue = nn.Parameter(eigvalue, requires_grad=True)
        self.eigvec = torch.from_numpy(graphwave[1].astype(np.float32)).transpose(0, 1).unsqueeze(-1)
        self.topk = topk

    def tokenEmb(self, x):
        # x: (B, T, N)
        x = x.unsqueeze(3)
        y = self.embeddings
        return x * y

    def pivotalconstruct(self, x, adj, k):
        x = x.squeeze(1)
        x = x.sum(dim=0)
        y = x.sum(dim=1).unsqueeze(0)
        adjp = torch.einsum('ij, jk->ik', x[:,:-1], x.transpose(0, 1)[1:,:]) / y
        adjp = adjp * adj
        score = adjp.sum(dim=0) + adjp.sum(dim=1)
        N = x.size(0)
        _, topk_indices = torch.topk(score,k)
        mask = torch.zeros(N, dtype=torch.bool,device=x.device)
        mask[topk_indices] = True
        masked_matrix = adjp * mask.unsqueeze(1) * mask.unsqueeze(0)

        # ========== --------------------------------
        adjp = F.relu(masked_matrix)
        row_sum = adjp.sum(dim=1, keepdim=True)
        row_sum = torch.clamp(row_sum, min=1e-8)
        adjp = adjp / row_sum
        # ========== --------------------------------

        
        # adjp = F.softmax(F.relu(masked_matrix), dim=1)
        return (adjp.unsqueeze(0))

    def forward(self, x):
        B, T, N = x.shape
        x_adj = x.unsqueeze(-1) # b t n 1
        x_adj = x_adj.permute(0, 3, 2, 1) # b 1  n t
        x = self.tokenEmb(x)  # b t n c
        bias = x

        x = x.permute(0, 3, 2, 1)  # b c n t

        x = self.temporal_conv1(x)  # b c n t

        x = x.permute(0, 3, 2, 1)  # b t n c

        #这里借鉴STWave图小波位置编码来增强局部性。
        phi = self.eigvec.squeeze(-1).to(x.device)  # [D, N]
        phi = phi.permute(-1,-2).to(x.device)  # [N, D]
        G_s = torch.diag(torch.exp(self.s * self.eigvalue)).to(x.device)  # [D, D]
        G_s_sqrt = torch.sqrt(G_s).to(x.device)  # [D, D]
        pe = torch.matmul(phi, G_s_sqrt).to(x.device)  # [N, D]
        # 加入位置编码（广播相加）
        x = x + pe  # [B, T, N, D]

        x = x.permute(0, 3, 2, 1)  # b c n t

        pivweight = nn.Parameter(torch.randn(self.num_nodes, self.num_nodes).to(x.device), requires_grad=True).to(x.device)
        adj_p = self.pivotalconstruct(x_adj, pivweight, self.topk)

        supports_a = self.supports + [adj_p]

        x = self.pgconv(x,supports_a)

        x = x.permute(0, 3, 2, 1)  # b t n c

        x = x + bias

        x = self.fc(x.transpose(1, 2).reshape(B, N, -1)).permute(0, 2, 1)
        return x
