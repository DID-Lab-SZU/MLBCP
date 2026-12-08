import math
import os
import random
import warnings
import numpy as np
import optuna
from optuna.samplers import TPESampler
from optuna.trial import Trial
from sklearn import metrics
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from utils import trainUtils
from utils.progress import WorkSplitter

warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


class BiasAwareExpert(nn.Module):
    def __init__(self, input_dim, hidden_dim=None, dropout=0.1):
        super(BiasAwareExpert, self).__init__()
        if hidden_dim is None:
            hidden_dim = max(input_dim // 2, 64)
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x):
        return self.net(x)


class AdaptiveGatingMechanism(nn.Module):
    def __init__(self, layer_dims):
        super(AdaptiveGatingMechanism, self).__init__()
        self.num_layers = len(layer_dims)
        self.gate_projectors = nn.ModuleList([
            nn.Linear(dim + 1, 1) for dim in layer_dims
        ])

    def forward(self, purified_embs, layer_logits, bias_embs):
        gate_scores = []
        for l in range(self.num_layers):
            e_tilde = purified_embs[l]  # [B, D_l]
            b_l = bias_embs[l]          # [B, D_l]
            bias_intensity = torch.norm(b_l, p=2, dim=-1, keepdim=True)  # [B, 1]
            gate_input = torch.cat([e_tilde, bias_intensity], dim=-1)     # [B, D_l + 1]
            score_l = self.gate_projectors[l](gate_input)                # [B, 1]
            gate_scores.append(score_l)

        gate_scores = torch.cat(gate_scores, dim=1)                      # [B, L]
        gate_weights = F.softmax(gate_scores, dim=-1)                    # [B, L]

        final_logit = torch.sum(gate_weights * layer_logits, dim=1, keepdim=True)  # [B, 1]

        return final_logit, gate_weights


class CounterfactualContrastiveModule(nn.Module):
    
    def __init__(self, tau=0.3, gamma=0.5, neg_num=8):
        super(CounterfactualContrastiveModule, self).__init__()
        self.tau = tau
        self.gamma = gamma
        # omega (neg_num): one positive counterfactual per anchor,
        # paired with up to omega semantically distinct negatives.
        self.neg_num = neg_num

    def _split_features(self, feat, dim_cfg):
        _, width = feat.shape
        embedding_dim = dim_cfg['embedding_dim']
        bias_width = 2 * embedding_dim
        if width <= bias_width or width % embedding_dim != 0:
            raise ValueError(
                f"Layer width {width} cannot be split into original features "
                f"and two popularity embeddings of width {embedding_dim}"
            )
        return feat[:, :-bias_width], feat[:, -bias_width:]

    def forward(self, layer_features, dim_cfg):
        total_loss = 0.0
        num_layers = len(layer_features)

        for l_feat in layer_features:
            B, D = l_feat.shape
            if B <= 1:
                continue

            e_ori, e_bias = self._split_features(l_feat, dim_cfg)

            e_anchor_norm = F.normalize(l_feat, p=2, dim=-1)
            e_ori_norm = F.normalize(e_ori, p=2, dim=-1)
            
            perm = (torch.arange(B, device=l_feat.device) + torch.randint(1, B, (1,)).item()) % B
            e_bias_perm = e_bias[perm]
            e_pos = torch.cat([e_ori, e_bias_perm], dim=1)
            e_pos_norm = F.normalize(e_pos, p=2, dim=-1)
            sim_pos = torch.sum(e_anchor_norm * e_pos_norm, dim=-1, keepdim=True) / self.tau  # [B, 1]

            sim_ori_matrix = torch.matmul(e_ori_norm, e_ori_norm.T)  # [B, B]
            neg_mask = sim_ori_matrix < self.gamma
            neg_mask.fill_diagonal_(False)

            layer_loss = 0.0
            valid_anchors = 0
            for i in range(B):
                valid_neg_indices = torch.where(neg_mask[i])[0]
                if len(valid_neg_indices) == 0:
                    continue
                if len(valid_neg_indices) > self.neg_num:
                    perm_neg = torch.randperm(len(valid_neg_indices))[:self.neg_num]
                    valid_neg_indices = valid_neg_indices[perm_neg]

                e_ori_negs = e_ori[valid_neg_indices]
                e_bias_anchor = e_bias[i].unsqueeze(0).repeat(len(valid_neg_indices), 1)
                e_neg_i = torch.cat([e_ori_negs, e_bias_anchor], dim=-1)
                e_neg_norm_i = F.normalize(e_neg_i, p=2, dim=-1)

                sim_neg_i = torch.matmul(e_neg_norm_i, e_anchor_norm[i].unsqueeze(-1)).squeeze(-1) / self.tau
                pos_val = torch.exp(sim_pos[i])
                neg_vals = torch.exp(sim_neg_i).sum()
                layer_loss += -torch.log(pos_val / (pos_val + neg_vals + 1e-8))
                valid_anchors += 1

            if valid_anchors:
                total_loss += layer_loss / valid_anchors

        return total_loss / max(num_layers, 1)



class MLBCPNet(nn.Module):
    def __init__(self, backbone_model, dim_cfg, dropout=0.1):
        super(MLBCPNet, self).__init__()
        self.backbone = backbone_model
        self.num_layers = backbone_model.num_layers
        self.dim_cfg = dim_cfg

        self.layer_dims = backbone_model.get_layer_dims()
        if len(self.layer_dims) != self.num_layers or len(set(self.layer_dims)) != 1:
            raise ValueError("A shared layer prediction head requires equal output widths at every layer")

        self.bias_experts = nn.ModuleList([
            BiasAwareExpert(input_dim=self.layer_dims[l], dropout=dropout) for l in range(self.num_layers)
        ])

        self.layer_classifier = nn.Linear(self.layer_dims[0], 1)

        self.adaptive_gate = AdaptiveGatingMechanism(layer_dims=self.layer_dims)

    def forward(self, x):
        e_init = self.backbone.getEmb(x)
        B = e_init.shape[0]
        e_tilde = e_init.view(B, -1)

        purified_embs = []
        bias_embs = []
        layer_features = []
        layer_logits = []

        for l in range(self.num_layers):
            e_curr = self.backbone.forward_layer(l, e_tilde)
            layer_features.append(e_curr)

            b_curr = self.bias_experts[l](e_curr)
            bias_embs.append(b_curr)

            e_tilde = e_curr - b_curr
            purified_embs.append(e_tilde)

            logit_l = self.layer_classifier(e_tilde)
            layer_logits.append(logit_l)

        layer_logits_tensor = torch.cat(layer_logits, dim=1)

        final_de_logit, gate_weights = self.adaptive_gate(purified_embs, layer_logits_tensor, bias_embs)

        return {
            'final_logit': final_de_logit,
            'layer_logits': layer_logits_tensor,
            'layer_features': layer_features,
            'gate_weights': gate_weights
        }


class BCPCTR(torch.nn.Module):
    def __init__(self, model_opt, dataset, model_name, optimizer, data_dir, bsize,
                 lr=1e-3, l2=1e-2, p=8, temp=0.3, gamma=0.3, lam=0.1,
                 cuda=0, source=None):
        super(BCPCTR, self).__init__()
        self.device = trainUtils.getDevice(cuda)
        self.dataset = dataset
        self.bs = bsize
        self.lam = lam
        self.source = source
        self.model_name = model_name

        self.dim_cfg = {'embedding_dim': model_opt['latent_dim']}

        self.backbone = trainUtils.getModel(model_name, model_opt, dataset, source).to(self.device)
        self.num_layers = getattr(self.backbone, 'num_layers', 16)

        self.mlbcp = MLBCPNet(
            backbone_model=self.backbone,
            dim_cfg=self.dim_cfg,
            dropout=model_opt.get('mlp_dropout', 0.1)
        ).to(self.device)

        self.ccm = CounterfactualContrastiveModule(tau=temp, gamma=gamma, neg_num=p).to(self.device)

        self.bce_loss = nn.BCEWithLogitsLoss(reduction='mean')

        self.optim = trainUtils.getOptim(self.mlbcp, optimizer, lr, l2)
        self.dataloader = trainUtils.getDataLoader(dataset, data_dir)

    def train_on_batch(self, label, data):
        self.mlbcp.train()
        self.optim.zero_grad()

        data, label = data.to(self.device), label.to(self.device).float().view(-1, 1)

        outputs = self.mlbcp(data)
        final_logit = outputs['final_logit']
        layer_logits = outputs['layer_logits']
        layer_features = outputs['layer_features']

        loss_gate = self.bce_loss(final_logit, label)

        loss_de = 0.0
        for l in range(self.num_layers):
            loss_de += self.bce_loss(layer_logits[:, l:l+1], label)
        loss_de = loss_de / self.num_layers

        loss_ccm = self.ccm(layer_features, self.dim_cfg)

        total_loss = loss_gate + self.lam * (loss_de + loss_ccm)

        total_loss.backward()
        self.optim.step()

        return total_loss.item(), loss_gate.item(), loss_de.item(), loss_ccm.item()

    def eval_on_batch(self, data):
        self.mlbcp.eval()
        with torch.no_grad():
            data = data.to(self.device)
            outputs = self.mlbcp(data)
            prob = torch.sigmoid(outputs['final_logit']).detach().cpu().numpy()
        return prob

    def evaluate(self, valid_data: list, eva_type=None):
        preds, trues = [], []
        for feature, user_id, item_id, label in valid_data:
            pred = self.eval_on_batch(feature)
            label = label.detach().cpu().numpy()
            preds.append(pred)
            trues.append(label)

        y_pred = np.concatenate(preds).astype("float64")
        y_true = np.concatenate(trues).astype("float64")

        auc = metrics.roc_auc_score(y_true, y_pred)
        logloss = metrics.log_loss(y_true, y_pred)
        return auc, logloss

    def fit(self, epochs, early_stop_cnt, with_test=True, save=False):
        early_stop_step = 0
        best_auc = 0.0
        best_logloss = 10000.0
        best_te_auc = 0.0
        best_te_logloss = 10000.0

        if self.source == 'unif':
            train_data = self.dataloader.get_train_data("utrain", batch_size=self.bs)
        elif self.source == 'combine':
            train_data = self.dataloader.get_comb_train_data("train", batch_size=self.bs)
        else:
            train_data = self.dataloader.get_train_data("train", batch_size=self.bs)

        valid_data = self.dataloader.get_train_data('val', batch_size=self.bs * 10)
        test_data = self.dataloader.get_train_data('test', batch_size=self.bs * 10) if with_test else None

        for epoch in tqdm(range(int(epochs)), desc="Training MLBCP"):
            for feature, user_id, item_id, label in train_data:
                _ = self.train_on_batch(label, feature)

            val_auc, val_loss = self.evaluate(valid_data, eva_type='valid')

            if val_auc > best_auc:
                best_auc = val_auc
                best_logloss = val_loss
                if with_test:
                    best_te_auc, best_te_logloss = self.evaluate(test_data, eva_type='test')
                early_stop_step = 0

                if save:
                    model_dir = 'save/'
                    os.makedirs(model_dir, exist_ok=True)
                    torch.save(self.mlbcp.state_dict(), f"{model_dir}{self.dataset}_{self.model_name}_{self.source}.pt")
            else:
                early_stop_step += 1
                if early_stop_step >= early_stop_cnt:
                    break

        return best_auc, best_logloss, best_te_auc, best_te_logloss


class Objective:
    def __init__(self, model_opt, dataset, model, optimizer, data_dir, seed, device, cuda, epoch=500, source=None):
        self.model_opt = model_opt
        self.dataset = dataset
        self.model = model
        self.source = source
        self.optimizer = optimizer
        self.data_dir = data_dir
        self.seed = seed
        self.device = device
        self.epoch = epoch
        self.cuda = cuda

    def __call__(self, trial: Trial) -> float:
        lr = trial.suggest_categorical('lr', [1e-3, 3e-4, 1e-4])
        l2 = trial.suggest_categorical('l2', [1e-3, 1e-4, 1e-5])
        batch_size = trial.suggest_categorical('bsize', [2048])
        lam = trial.suggest_categorical('lam', [1e-4, 1e-3, 1e-2, 1e-1, 1.0])
        temp = trial.suggest_categorical('t', [0.1, 0.3, 0.5, 0.7, 0.9])
        p = trial.suggest_categorical('p', [2, 4, 8, 16, 32])  # omega: negatives per positive

        setup_seed(self.seed)

        model = BCPCTR(
            self.model_opt, self.dataset, self.model, self.optimizer, self.data_dir,
            bsize=int(batch_size), lr=lr, l2=l2, p=p, temp=temp, gamma=0.3, lam=lam,
            cuda=self.cuda, source=self.source
        ).to(self.device)

        best_auc, best_logloss, best_te_auc, best_te_logloss = model.fit(self.epoch, early_stop_cnt=5)
        return best_auc


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def mlbcp_runner(model_opt, dataset, model, data_dir, source=None, seed=0, bsize=2048, lr=1e-3, l2=1e-4,
                 p=8, temp=0.3, gamma=0.3, lam=0.1, n_trials=100, epoch=500, cuda=0,
                 searcher='grid', optimizer='Adam', with_test=True, save=False):
    setup_seed(seed)
    device = torch.device(f'cuda:{cuda}' if torch.cuda.is_available() and cuda >= 0 else 'cpu')

    if searcher == 'optuna':
        objective = Objective(model_opt, dataset, model, optimizer, data_dir, seed, device, cuda, epoch, source)
        study = optuna.create_study(sampler=TPESampler(seed=seed), direction='maximize')
        study.optimize(objective, n_trials=n_trials)
        return study.trials_dataframe(), study.best_params

    elif searcher == 'grid':
        model_instance = BCPCTR(
            model_opt, dataset, model, optimizer, data_dir, bsize=bsize,
            lr=lr, l2=l2, p=p, temp=temp, gamma=gamma, lam=lam,
            cuda=cuda, source=source
        ).to(device)

        best_auc, best_logloss, best_te_auc, best_te_logloss = model_instance.fit(
            epoch, early_stop_cnt=5, with_test=with_test, save=save
        )
        print(f"Validation AUC: {best_auc:.4f}, LogLoss: {best_logloss:.4f} | Test AUC: {best_te_auc:.4f}, LogLoss: {best_te_logloss:.4f}")
        return best_auc, best_logloss, best_te_auc, best_te_logloss
