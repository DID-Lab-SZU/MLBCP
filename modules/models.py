import torch
import torch.nn as nn
import torch.nn.functional as F
from modules.layers import MultiLayerPerceptron, FactorizationMachine, FeaturesLinear, FeatureEmbedding, WukongLayer, HSTUBlock, RankMixerLayer, InteractionAggregrationLayer
import modules.layers as layer


class BasicModel(torch.nn.Module):
    def __init__(self, opt):
        super(BasicModel, self).__init__()
        self.latent_dim = opt["latent_dim"]
        self.feature_num = opt["feat_num"]
        self.field_num = opt["field_num"]
        self.embedding = FeatureEmbedding(self.feature_num, self.latent_dim)
        self.num_layers = opt.get("num_layers", 16)

    def getEmb(self, x):
        return self.embedding(x)

    def get_layer_dims(self):
        raise NotImplementedError

    def forward_layer(self, layer_idx, x_in):
        raise NotImplementedError



class DNN(BasicModel):
    def __init__(self, opt):
        super(DNN, self).__init__(opt)
        embed_dims = opt["mlp_dims"]
        dropout = opt.get("mlp_dropout", 0.1)
        use_bn = opt.get("use_bn", False)
        self.dnn_dim = self.field_num * self.latent_dim
        self.num_layers = len(embed_dims)
        self.embed_dims = embed_dims

        self.layers = nn.ModuleList()
        in_d = self.dnn_dim
        for d in embed_dims:
            layer_seq = []
            layer_seq.append(nn.Linear(in_d, d))
            if use_bn:
                layer_seq.append(nn.BatchNorm1d(d))
            layer_seq.append(nn.ReLU())
            layer_seq.append(nn.Dropout(dropout))
            self.layers.append(nn.Sequential(*layer_seq))
            in_d = d

        self.classifier = nn.Linear(in_d, 1)

    def get_layer_dims(self):
        return self.embed_dims

    def forward_layer(self, layer_idx, x_in):
        return self.layers[layer_idx](x_in)

    def forward(self, x):
        x_embedding = self.embedding(x)
        x_feat = x_embedding.view(-1, self.dnn_dim)
        for l in self.layers:
            x_feat = l(x_feat)
        return self.classifier(x_feat)


class Wukong(BasicModel):
    """Wukong interaction stack adapted to MLBCP's layer-wise interface."""

    def __init__(self, opt):
        super().__init__(opt)
        self.num_layers = opt.get("num_layers", 16)
        self.num_emb_lcb = opt["num_embed_lcb"]
        self.num_emb_fmb = opt["num_embed_fmb"]
        self.output_fields = self.num_emb_lcb + self.num_emb_fmb
        self.interaction_layers = nn.ModuleList()
        input_fields = self.field_num
        for _ in range(self.num_layers):
            self.interaction_layers.append(WukongLayer(
                input_fields, self.latent_dim, self.num_emb_lcb,
                self.num_emb_fmb, opt["rank_fmb"], opt["fm_mlp_dims"],
                opt.get("mlp_dropout", 0.0),
            ))
            input_fields = self.output_fields

    def get_layer_dims(self):
        return [self.output_fields * self.latent_dim] * self.num_layers

    def forward_layer(self, layer_idx, x_in):
        input_fields = self.field_num if layer_idx == 0 else self.output_fields
        x_in = x_in.reshape(-1, input_fields, self.latent_dim)
        return self.interaction_layers[layer_idx](x_in).flatten(start_dim=1)

    def forward(self, x):
        features = self.getEmb(x).flatten(start_dim=1)
        for layer_idx in range(self.num_layers):
            features = self.forward_layer(layer_idx, features)
        return features


class RankMixer(BasicModel):
    """RankMixer interaction stack adapted to MLBCP's layer-wise interface."""

    def __init__(self, opt):
        super().__init__(opt)
        self.num_layers = opt.get("num_L", 16)
        self.rank_mixer_layers = nn.ModuleList([
            RankMixerLayer(self.field_num, self.latent_dim, self.field_num,
                           opt["expansion_rate"])
            for _ in range(self.num_layers)
        ])

    def get_layer_dims(self):
        return [self.field_num * self.latent_dim] * self.num_layers

    def forward_layer(self, layer_idx, x_in):
        x_in = x_in.reshape(-1, self.field_num, self.latent_dim)
        return self.rank_mixer_layers[layer_idx](x_in).flatten(start_dim=1)

    def forward(self, x):
        features = self.getEmb(x).flatten(start_dim=1)
        for layer_idx in range(self.num_layers):
            features = self.forward_layer(layer_idx, features)
        return features


class HSTU(BasicModel):
    """Residual HSTU stack with layer-wise access for MLBCP."""

    def __init__(self, opt):
        super().__init__(opt)
        self.num_layers = opt["hstu_layers"]
        self.layers = nn.ModuleList([
            HSTUBlock(self.latent_dim, opt["num_heads"], opt["hstu_dropout"])
            for _ in range(self.num_layers)
        ])
        self.mlp = MultiLayerPerceptron(
            self.field_num * self.latent_dim,
            opt["mlp_dims"],
            opt["mlp_dropout"],
            output_layer=True,
            use_bn=opt["use_bn"],
        )

    def get_layer_dims(self):
        return [self.field_num * self.latent_dim] * self.num_layers

    def forward_layer(self, layer_idx, x_in):
        features = x_in.reshape(-1, self.field_num, self.latent_dim)
        return (features + self.layers[layer_idx](features)).flatten(start_dim=1)

    def inference(self, x_emb):
        features = x_emb.flatten(start_dim=1)
        for layer_idx in range(self.num_layers):
            features = self.forward_layer(layer_idx, features)
        return self.mlp(features)

    def forward(self, x):
        return self.inference(self.getEmb(x))
