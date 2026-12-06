"""The four Case2 RLC comparison architectures, kept identical to the original pilot.

QuantityGNN and MechanismGNN names are abbreviated QGNN and MGNN in reports.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

MODELS = ("MLP", "QuantityGNN", "MechanismGNN", "BalancedMechanismGNN")

class Attention(nn.Module):
    def __init__(self,width=32,heads=4):
        super().__init__();self.width=width;self.heads=heads;self.transform=nn.Linear(width,width,bias=False)
        self.src=nn.Parameter(torch.empty(heads,width//heads));self.dst=nn.Parameter(torch.empty(heads,width//heads))
        nn.init.xavier_uniform_(self.src);nn.init.xavier_uniform_(self.dst)
    def forward(self,h,adjacency):
        b,n,_=h.shape;z=self.transform(h).reshape(b,n,self.heads,self.width//self.heads)
        a=(z*self.src).sum(-1).permute(0,2,1);c=(z*self.dst).sum(-1).permute(0,2,1)
        logits=F.leaky_relu(c.unsqueeze(-1)+a.unsqueeze(-2),.2).masked_fill(~adjacency[None,None],-torch.inf)
        y=logits.softmax(-1)@z.permute(0,2,1,3)
        return F.elu(y.permute(0,2,1,3).reshape(b,n,self.width))


class Case2Model(nn.Module):
    def __init__(self, data, kind):
        super().__init__()
        nq, qw = data["Xq"].shape[1:]
        nm, mw = data["Xm"].shape[1:]
        cw = data["C"].shape[1]
        if kind not in MODELS or nm != 6:
            raise ValueError("Expected one of the four RLC comparison models and six mechanisms")
        self.kind = kind
        self.is_mlp = kind == "MLP"
        if self.is_mlp:
            self.body = nn.Sequential(nn.Linear(nq * qw + nm * mw + cw, 64), nn.ELU(),
                                      nn.Linear(64, 32), nn.ELU())
            width = 32
        else:
            ordinary = kind == "QuantityGNN"
            n = nq if ordinary else nq + nm
            self.q = nn.Linear(qw + nm * mw if ordinary else qw, 32)
            self.m = nn.Linear(mw, 32)
            self.node_id = nn.Parameter(torch.randn(n, 32) * .01)
            self.layers = nn.ModuleList([Attention(), Attention()])
            self.gate = nn.Linear(32, 1)
            edges = data["quantity_edge_index"] if ordinary else data["edge_index"]
            adjacency = torch.eye(n, dtype=torch.bool)
            adjacency[edges[1], edges[0]] = True
            self.register_buffer("adjacency", adjacency)
            links = torch.zeros(nq, nm, dtype=torch.float32)
            for a, b in data["edge_index"].T:
                if a < nq and nq <= b < nq + nm:
                    links[a, b - nq] = 1.
            self.register_buffer("mechanism_to_quantity", links)
            self.shared = nn.Sequential(nn.Linear(n + cw, 32), nn.ELU())
            width = 32
        self.y_head = nn.Sequential(nn.Linear(width, 1), nn.Softplus())
        self.gain_head = nn.Linear(width, 6)

    def forward(self, q, m, c):
        if self.is_mlp:
            h = self.body(torch.cat([q.flatten(1), m.flatten(1), c], dim=-1))
        else:
            if self.kind == "QuantityGNN":
                local = (m[:, None] * self.mechanism_to_quantity[None, :, :, None]).flatten(2)
                h = self.q(torch.cat([q, local], dim=-1))
            else:
                h = torch.cat([self.q(q), self.m(m)], dim=1)
            h = F.elu(h + self.node_id)
            for layer in self.layers:
                h = h + layer(h, self.adjacency)
            relevance = self.gate(h).squeeze(-1).sigmoid()
            h = self.shared(torch.cat([relevance, c], dim=-1))
        return self.y_head(h).squeeze(-1), self.gain_head(h)

