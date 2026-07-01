import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

from .STFE import stfe
from .attention import SelfAttention
from .loss import dual_view_loss
from argparse import Namespace
from .tcnAndPivoGCN import TCNAndPivGCN


class Hybrid_Periodic_Pattern(nn.Module):
    def __init__(self, period_len, num_nodes, adj, init_npy_path):
        super(Hybrid_Periodic_Pattern, self).__init__()
        self.period_len = period_len
        self.num_nodes = num_nodes
        self.A = adj

        self.linear1 = nn.Linear(num_nodes, num_nodes)
        self.linear2 = nn.Linear(2 * num_nodes, num_nodes)

        # patchAttention
        self.linear3 = nn.Linear(2 * num_nodes, num_nodes)
        if self.period_len == 288:
            self.attention_p1 = SelfAttention(12)
        elif self.period_len == 2016:
            self.attention_p2 = SelfAttention(288)

        self.attention_t = SelfAttention(num_nodes)
        self.attention_s = SelfAttention(period_len)

        self.init_cycle(init_npy_path)

    def init_cycle(self, init_npy_path=None):
        init_data = np.load(init_npy_path)
        assert init_data.shape == (self.period_len, self.num_nodes), \
                f"Expected shape {(self.period_len, self.num_nodes)}, but got {init_data.shape}"
        self.data = nn.Parameter(torch.from_numpy(init_data).float(), requires_grad=True)

    def forward(self, index, length):
        gather_index = (index.view(-1, 1) + torch.arange(length, device=index.device).view(1, -1)) % self.period_len

        data = self.data
        data = torch.einsum('ln,nv->lv', (data, self.A.to(data.device)))
        data = self.linear1(data)
        data = F.relu(data)

        data_t = self.attention_t(data)
        data_s = self.attention_s(data.transpose(0, 1)).transpose(0, 1)

        #  patchAttention
        if data.shape[0] == 288:
            data_p1 = data.reshape(24 * self.num_nodes, 12)
            data_patch = self.attention_p1(data_p1)

        elif data.shape[0] == 2016:
            data_p1 = data.reshape(7 * self.num_nodes, 288)
            data_patch = self.attention_p2(data_p1)

        data_patch = data_patch.reshape(self.period_len, self.num_nodes)
        data_t = self.linear3(torch.cat([data_t, data_patch], dim=-1))
        # -------------

        data = self.linear2(torch.cat([data_t, data_s], dim=-1))

        return data[gather_index.long()]


class EPD(nn.Module):
    def __init__(self, **model_args):
        super().__init__()
        configs = Namespace(**model_args)
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.num_nodes = configs.num_nodes
        self.alpha = configs.alpha
        self.F_low = configs.F_low

        # 周期/周期间嵌入
        self.daily_emb = Hybrid_Periodic_Pattern(
            period_len=configs.time_of_day_size,
            num_nodes=self.num_nodes,
            adj=configs.adj,
            init_npy_path=configs.init_path_daily
        )
        self.weekly_emb = Hybrid_Periodic_Pattern(
            period_len=configs.day_of_week_size * configs.time_of_day_size,
            num_nodes=self.num_nodes,
            adj=configs.adj,
            init_npy_path=configs.init_path_weekly
        )
        self.tcnAndPivo = TCNAndPivGCN(self.num_nodes,self.seq_len,self.pred_len,configs.embed_size,configs.hidden_size,configs.fc_hidden_size,configs.supports,configs.graphwave,configs.topk)

        # 门控1：周期特征专用 → 输出 g1
        self.gate_period = nn.Sequential(
            nn.Linear(self.num_nodes, 1),
            nn.Sigmoid()
        )
        # 门控2：残差特征专用 → 输出 g2
        self.gate_res = nn.Sequential(
            nn.Linear(self.num_nodes, 1),
            nn.Sigmoid()
        )

    def forward(self, history_data: torch.Tensor, future_data: torch.Tensor, batch_seen: int, epoch: int, train: bool,** kwargs):
        x = history_data[..., 0]
        index_daily = history_data[..., 1] * self.daily_emb.period_len
        index_daily = index_daily[:, -1, 0]
        index_weekly = history_data[..., 1] * self.daily_emb.period_len + history_data[..., 2] * self.weekly_emb.period_len
        index_weekly = index_weekly[:, -1, 0]

        # 周期分支
        S_D_in = self.daily_emb(index_daily, self.seq_len)
        S_W_in = self.weekly_emb(index_weekly, self.seq_len)
        S_in = S_D_in + S_W_in
        residual_in = x - S_in

        # 残差预测
        residual_out = self.tcnAndPivo(residual_in)
        # 周期预测
        S_D_out = self.daily_emb((index_daily + self.seq_len) % self.daily_emb.period_len, self.pred_len)
        S_W_out = self.weekly_emb((index_weekly + self.seq_len) % self.weekly_emb.period_len, self.pred_len)
        S_out = S_D_out + S_W_out
        # 总输出
        y = residual_out + S_out
        #DVA损失（标量）
        loss_low_y, loss_high_y = dual_view_loss(y, S_out, residual_out, self.F_low)
        periodic_mean = S_out.mean(dim=1)
        residual_mean = residual_out.mean(dim=1)

        g1 = self.gate_period(periodic_mean).mean()  # 周期门控
        g2 = self.gate_res(residual_mean).mean()     # 残差门控
        #门控融合
        g = (g1) / (g1 + g2)
        # 4. 门控加权DVA损失
        dva_loss = g * loss_low_y + (1 - g) * loss_high_y
        # 总损失
        loss =  dva_loss * self.alpha
        return {"prediction": y.unsqueeze(-1), "dual_view_loss": loss}