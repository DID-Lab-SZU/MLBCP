import torch
import logging
import os
import pickle
import sys

import modules.models as models

from dataloader import tfloader


def getModel(model: str, opt, dataset=None, source=None):
    model = model.lower()
    opt['use_bn'] = False

    if model == "wukong":
        return models.Wukong(opt)
    elif model == "hstu":
        return models.HSTU(opt)
    elif model == "rankmixer":
        return models.RankMixer(opt)
    else:
        raise ValueError("Invalid model type: {}".format(model))


def getOptim(network, optim, lr, l2):
    params = network.parameters()
    optim = optim.lower()
    if optim == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=l2)
    elif optim == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=l2)
    else:
        raise ValueError("Invalid optmizer type:{}".format(optim))


def getDevice(device_id):
    # print(device_id)
    if device_id != -1:
        assert torch.cuda.is_available(), "CUDA is not available"
        # torch.cuda.set_device(device_id)
        return torch.device('cuda')
    else:
        return torch.device('cpu')


def getDataLoader(dataset: str, path):
    dataset = dataset.lower()
    if dataset == 'frappe':
        return tfloader.FrappeLoader(path)
    elif dataset == 'movielens':
        return tfloader.MovieLensLoader(path)
    elif dataset == 'microvideo':
        return tfloader.MicroVideoLoader(path)
    elif dataset == 'taobao':
        return tfloader.TaobaoLoader(path)


def get_stats(path):
    defaults_path = os.path.join(path + "/defaults.pkl")
    with open(defaults_path, 'rb') as fi:
        defaults = pickle.load(fi)
    return [i + 1 for i in list(defaults.values())]


def get_log(name=""):
    FORMATTER = logging.Formatter(fmt="[{asctime}]:{message}", style='{')
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    ch = logging.StreamHandler(stream=sys.stdout)
    ch.setFormatter(FORMATTER)
    logger.addHandler(ch)
    return logger
