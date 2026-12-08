import argparse
import os

from utils.modelnames import models
from utils.io import load_yaml
from utils.argcheck import check_int_positive
from experiment.tuning import hyper_parameter_tuning

import sys
from utils import trainUtils


def main(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.cuda)

    sys.path.extend(["./modules", "./dataloader", "./utils"])

    if args.dataset.lower() == "frappe":
        field_dim = trainUtils.get_stats("data/frappe/stats2")
        data_dir = "data/frappe/tfrecord2"
        field = len(field_dim)
        feature = sum(field_dim)
    elif args.dataset.lower() == "movielens":
        field_dim = trainUtils.get_stats("data/movielens/stats2")
        data_dir = "data/movielens/tfrecord2"
        field = len(field_dim)
        feature = sum(field_dim)
    elif args.dataset.lower() == "microvideo":
        field_dim = trainUtils.get_stats("data/microvideo/stats2")
        data_dir = "data/microvideo/tfrecord2"
        field = len(field_dim)
        feature = sum(field_dim)
    else:
        field_dim = trainUtils.get_stats("data/taobao/stats2")
        data_dir = "data/taobao/tfrecord2"
        field = len(field_dim)
        feature = sum(field_dim)
        
    model_opt = {
        "latent_dim": args.dim, "feat_num": feature, "field_num": field, "mlp_dropout": args.mlp_dropout,
        "use_bn": args.mlp_bn, "mlp_dims": args.mlp_dims, "cross": args.cross,
        "cross": args.cross,
        "num_layers": args.num_layers,
        "num_embed_lcb": args.num_embed_lcb,
        "num_embed_fmb": args.num_embed_fmb,
        "rank_fmb": args.rank_fmb,
        "fm_mlp_dims": args.fm_mlp_dims,
        "num_D": args.num_D,
        "num_L": args.num_L,
        "expansion_rate": args.expansion_rate,
        "hstu_layers": args.hstu_layers,
        "num_heads": args.num_heads,
        "hstu_dropout": args.hstu_dropout,
    }

    opt = {"model_opt": model_opt, "dataset": args.dataset, "model": args.model, "data_dir": data_dir,
           "cuda": args.cuda, "source": args.source}
    print(opt)

    params = load_yaml(args.grid)
    params['models'] = {params['models']: models[params['models']]}

    hyper_parameter_tuning(model_opt, params, dataset=args.dataset, model=args.model,
                           save_path=args.dataset+'/'+args.model+'/'+args.table_name, data_dir=data_dir, cuda=args.cuda,
                           source=args.source, seed=args.seed)


if __name__ == "__main__":
    # Commandline arguments
    parser = argparse.ArgumentParser(description="CTR ParameterTuning")
    # 'coat' or 'kuairand'
    parser.add_argument("-dataset", type=str, help="specify dataset", default="frappe")
    # 'fm' or 'dcn' or 'dnn' or 'deepfm'
    parser.add_argument("-model", type=str, help="specify model", default="wukong")

    parser.add_argument('-y', dest='grid', default='config/bcp_ctr.yml')
    parser.add_argument('-tb', dest='table_name', default="op_fm_bias.csv")
    parser.add_argument('-sr', dest='source', default='bias')  # 'unif' or 'combine' or 'bias' or None
    parser.add_argument("-dim", type=int, help="embedding dimension", default=16)
    parser.add_argument("-mlp_dims", type=int, nargs='+', default=[1024, 512, 256], help="mlp layer size")
    parser.add_argument("-mlp_dropout", type=float, default=0.0, help="mlp dropout rate")
    parser.add_argument("-mlp_bn", action="store_true", default=False, help="mlp batch normalization")
    parser.add_argument("-cross", type=int, help="cross layer", default=3)
    parser.add_argument('-s', dest='seed', type=check_int_positive, default=0)
    parser.add_argument("--num_layers", type=int, default=16, help="number of interaction layers in Wukong")
    parser.add_argument("--num_embed_lcb", type=int, default=16,
                        help="number of embedding in Linear Compress Block in Wukong")
    parser.add_argument("--num_embed_fmb", type=int, default=16,
                        help="number of embedding in Factorization Machine Block in Wukong")
    parser.add_argument("--rank_fmb", type=int, default=24, help="rank in Wukong")
    parser.add_argument("--fm_mlp_dims", type=int, nargs='+', default=[512, 512],
                        help="sub-mlp within the FM Block in Wukong")
    parser.add_argument("--num_D",
                        type=int,
                        default=16,
                        help="number of Token D dim")
    parser.add_argument("--num_L",
                        type=int,
                        default=16,
                        help="number of layers in RankMixer")
    parser.add_argument("--expansion_rate",
                        type=int,
                        default=2,
                        help="expansion rate in RankMixer")
    parser.add_argument("--hstu_layers",
                        type=int,
                        default=16,
                        help="number of layers in HSTU")
    parser.add_argument("--num_heads",
                        type=int,
                        default=2,
                        help="number of heads in HSTU")
    parser.add_argument("--hstu_dropout",
                        type=float,
                        default=0.1,
                        help="dropout rate in HSTU")
    parser.add_argument("-cuda", type=int, choices=range(-1, 8), default=0, help="device info")

    args = parser.parse_args()
    print('wukong layer: ', args.num_layers)
    main(args)
