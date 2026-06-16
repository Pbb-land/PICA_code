
from . import yacs
from .yacs import CfgNode as CN
import argparse
import os
import numpy as np
import pprint

cfg = CN()



def parse_cfg(cfg, opt):
    cfg.test_mode=opt.test
    cfg.seed=opt.seed
    cfg.iters=opt.iters
    cfg.ckpt=opt.ckpt
    cfg.hood_infer=opt.hood
    cfg.hood_train=opt.hood_train
    cfg.tryon=opt.tryon
    cfg.cfg_file=opt.cfg_file

   


def make_cfg(opt):
    with open(opt.cfg_file, 'r') as f:
        current_cfg = yacs.load_cfg(f)

    if 'parent_cfg' in current_cfg.keys():
        with open(current_cfg.parent_cfg, 'r') as f:
            parent_cfg = yacs.load_cfg(f)
        cfg.merge_from_other_cfg(parent_cfg)

    cfg.merge_from_other_cfg(current_cfg)
    # breakpoint()

    parse_cfg(cfg, opt)
    # pprint.pprint(cfg)
    return cfg

parser = argparse.ArgumentParser()
# parser.add_argument('path', type=str)

parser.add_argument('--test', action='store_true', help="test mode")
parser.add_argument('--hood', action='store_true', help="hood infer mode")
parser.add_argument('--hood_train', action='store_true', help="hood train mode")
parser.add_argument('--tryon', type=str, default='')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--iters', type=int, default=3000, help="training iters")
parser.add_argument('--ckpt', type=str, default='latest')
parser.add_argument("--cfg_file", default="configs/default.yaml", type=str)




opt = parser.parse_args()

cfg = make_cfg(opt)

if cfg.tryon != '':
    cfg.tryon_mode =True
else:
    cfg.tryon_mode =False
