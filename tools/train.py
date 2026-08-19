"""by lyuwenyu
"""

import os 
import sys 
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import argparse

import src.misc.dist as dist 
from src.core import YAMLConfig 
from src.solver import TASKS


def main(args, ) -> None:
    '''main
    '''
    dist.init_distributed()
    if args.seed is not None:
        dist.set_seed(args.seed)

    assert not all([args.tuning, args.resume]), \
        'Only support from_scrach or resume or tuning at one time'

    cfg_overrides = {
        'resume': args.resume,
        'use_amp': args.amp,
        'tuning': args.tuning,
    }

    # 中文注释：命令行参数仅覆盖评估模态缺失配置，不影响原 YAML 中的其他设置。
    modal_dropout_override = {}
    if args.eval_missing_ratio is not None:
        if not 0.0 <= args.eval_missing_ratio <= 1.0:
            raise ValueError('--eval-missing-ratio must be in [0, 1].')

    if args.eval_missing_modality is not None:
        if args.eval_missing_modality == 'none':
            modal_dropout_override.update(
                enabled=False,
                modality='none',
                ratio=0.0,
            )
        else:
            ratio = 1.0 if args.eval_missing_ratio is None else args.eval_missing_ratio
            modal_dropout_override.update(
                enabled=ratio > 0.0,
                modality=args.eval_missing_modality,
                ratio=ratio,
            )
    elif args.eval_missing_ratio is not None:
        modal_dropout_override.update(
            enabled=args.eval_missing_ratio > 0.0,
            ratio=args.eval_missing_ratio,
        )

    if args.eval_missing_seed is not None:
        if args.eval_missing_seed < 0:
            raise ValueError('--eval-missing-seed must be non-negative.')
        modal_dropout_override['seed'] = args.eval_missing_seed

    if modal_dropout_override:
        cfg_overrides['eval_modal_dropout'] = modal_dropout_override

    # 中文注释：该参数只由全局输入熵实验入口提供，不影响原 CMAFF 入口。
    # ratio=1 的完整模态缺失 test-only 自动逐样本输出；部分缺失实验默认关闭，
    # 可用 --print-entropy-weights 显式开启。训练阶段始终关闭，避免每轮验证刷屏。
    if hasattr(args, 'print_entropy_weights'):
        print_entropy_weights = args.print_entropy_weights
        if print_entropy_weights is None:
            effective_ratio = (
                1.0 if args.eval_missing_ratio is None
                else float(args.eval_missing_ratio)
            )
            print_entropy_weights = (
                args.test_only
                and args.eval_missing_modality in ('visible', 'infrared')
                and effective_ratio == 1.0
            )
        cfg_overrides['eval_entropy_weights'] = bool(
            args.test_only and print_entropy_weights
        )

    cfg = YAMLConfig(args.config, **cfg_overrides)

    solver = TASKS[cfg.yaml_cfg['task']](cfg)
    
    if args.test_only:
        solver.val()
    else:
        solver.fit()


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str, )
    parser.add_argument('--resume', '-r', type=str, )
    parser.add_argument('--tuning', '-t', type=str, )
    parser.add_argument('--test-only', action='store_true', default=False,)
    parser.add_argument('--amp', action='store_true', default=False,)
    parser.add_argument('--seed', type=int, help='seed',)
    parser.add_argument(
        '--eval-missing-modality',
        choices=('none', 'visible', 'infrared', 'random'),
        default=None,
        help='Evaluation-only missing modality. random chooses visible or infrared per selected sample.',
    )
    parser.add_argument(
        '--eval-missing-ratio',
        type=float,
        default=None,
        help='Per-sample modality-missing probability in [0, 1].',
    )
    parser.add_argument(
        '--eval-missing-seed',
        type=int,
        default=None,
        help='Optional fixed seed for reproducible modality dropout. Omit it for a new subset each run.',
    )
    args = parser.parse_args()

    main(args)
