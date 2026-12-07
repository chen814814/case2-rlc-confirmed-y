"""Case 1 versions of the four Case 2 single-Y regressors."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

MODELS=('MLP','QuantityGNN','MechanismGNN','BalancedMechanismGNN')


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


class Regressor(nn.Module):
    """GAT -> learned node relevance -> NN -> exactly one positive Y.

    QuantityGNN has no mechanism nodes but receives exactly the same mechanism
    descriptors as local quantity-node attributes. This controls feature access
    when comparing the node construction, rather than changing both at once.
    """
    def __init__(self,data,kind):
        super().__init__()
        if kind not in MODELS:raise ValueError('Unknown model')
        self.kind=kind;nq,qw=data['Xq'].shape[1:];nm,mw=data['Xm'].shape[1:];cw=data['C'].shape[1]
        if nm!=3:raise ValueError('Case 1 requires three mechanism nodes')
        if kind=='MLP':
            self.head=nn.Sequential(nn.Linear(nq*qw+nm*mw+cw,64),nn.ELU(),nn.Linear(64,32),nn.ELU(),nn.Linear(32,1),nn.Softplus())
            return
        ordinary=kind=='QuantityGNN';n=nq if ordinary else nq+nm
        self.q=nn.Linear(qw+nm*mw if ordinary else qw,32);self.m=nn.Linear(mw,32)
        self.node_id=nn.Parameter(torch.randn(n,32)*.01);self.layers=nn.ModuleList([Attention(),Attention()]);self.gate=nn.Linear(32,1)
        self.head=nn.Sequential(nn.Linear(n+cw,32),nn.ELU(),nn.Linear(32,1),nn.Softplus())
        edges=data['quantity_edge_index'] if ordinary else data['edge_index'];adj=torch.eye(n,dtype=torch.bool)
        adj[edges[1],edges[0]]=True;self.register_buffer('adjacency',adj)
        link=torch.zeros(nq,nm,dtype=torch.float32)
        for a,b in data['edge_index'].T:
            if a<nq and nq<=b<nq+nm:link[a,b-nq]=1.
        self.register_buffer('mechanism_to_quantity',link)
    def forward(self,q,m,c,return_relevance=False):
        if self.kind=='MLP':
            y=self.head(torch.cat([q.flatten(1),m.flatten(1),c],-1)).squeeze(-1)
            return (y,None) if return_relevance else y
        if self.kind=='QuantityGNN':
            local=(m[:,None,:,:]*self.mechanism_to_quantity[None,:,:,None]).flatten(2)
            h=self.q(torch.cat([q,local],-1))
        else:h=torch.cat([self.q(q),self.m(m)],1)
        h=F.elu(h+self.node_id)
        for layer in self.layers:h=h+layer(h,self.adjacency)
        relevance=self.gate(h).squeeze(-1).sigmoid();y=self.head(torch.cat([relevance,c],-1)).squeeze(-1)
        return (y,relevance) if return_relevance else y


def interval_loss(prediction,lower,upper,weights):
    distance=F.relu(lower-prediction)+F.relu(prediction-upper)
    # Normalize configuration weights globally; batch normalization would cancel
    # weak confidence in single-sample or all-weak batches.
    return torch.mean(weights*distance.square())
