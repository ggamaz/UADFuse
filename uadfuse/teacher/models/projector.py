import math

import torch
from torch import nn

from .modeling_connector import ConnectorConfig, ConnectorEncoder


class ConceptExtractor(nn.Module):
    def __init__(
        self,
        config,
        dtype=torch.bfloat16,
    ):
        super().__init__()
        self.config = config

        self.connector = ConnectorEncoder(ConnectorConfig(**config))
        self.dtype = dtype

        vlm_hidden_size = config.vlm_hidden_size
        num_hidden_states = config.num_hidden_states
        connector_hidden = config.hidden_size
        pool_dim = config.out_pool_dim
        seq_dim = config.out_seq_dim

        self.projector_1 = nn.Linear(
            vlm_hidden_size * num_hidden_states, connector_hidden, dtype=dtype
        )
        self.projector_2 = nn.Linear(connector_hidden, pool_dim, dtype=dtype)
        self.projector_3 = nn.Linear(connector_hidden, seq_dim, dtype=dtype)

        for proj in (self.projector_2, self.projector_3):
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)

    def forward(self, x):
        x = self.connector(self.projector_1(x))
        pooled_out = self.projector_2(x.mean(1))
        seq_out = self.projector_3(x)
        return pooled_out, seq_out


class MetaQuery(nn.Module):
    def __init__(self, num_queries, hidden_size):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(num_queries, hidden_size))
        nn.init.normal_(self.weight, std=1 / math.sqrt(hidden_size))
