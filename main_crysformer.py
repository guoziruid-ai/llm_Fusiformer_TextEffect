import argparse
import datetime
import json
import numpy as np
import os
import time
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

if __package__:
    from .crysformer import Crysformer
    from .data import MP2018_SEED, get_dataset
    from .engine import evaluate, train_one_epoch
    from .tools import misc
    from .tools.misc import NativeScalerWithGradNormCount as NativeScaler
    from .tools.weight_decay import add_weight_decay, normalized_adamw_decay
else:
    from crysformer import Crysformer
    from data import MP2018_SEED, get_dataset
    from engine import evaluate, train_one_epoch
    from tools import misc
    from tools.misc import NativeScalerWithGradNormCount as NativeScaler
    from tools.weight_decay import add_weight_decay, normalized_adamw_decay

DEFAULT_DATA = Path(__file__).resolve().parent / "datasets" / "megnet.json"
PAPER_LR = 1e-3


def get_args_parser():
    parser = argparse.ArgumentParser('Crysformer crystal property regression')
    parser.add_argument('--batch_size', default=64, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * world size)')
    parser.add_argument('--epochs', default=300, type=int)

    # Model parameters
    parser.add_argument('--model', default='crysformer_small', type=str, metavar='MODEL',
                        help='Name of model to train')

    parser.add_argument('--inputs', default=['graph', 'line_graph'], type=str, nargs='+',
                        help='List of input features')
    parser.add_argument('--targets', default=['e_form'], nargs='+')
    parser.add_argument('--depth', default=6, type=int)
    parser.add_argument('--edge_input_dim', default=80, type=int)
    parser.add_argument('--triplet_input_dim', default=40, type=int)
    parser.add_argument('--embed_dim', default=128, type=int)
    parser.add_argument('--num_heads', default=8, type=int)

    parser.add_argument('--drop_path', type=float, default=0.1, metavar='PCT',
                        help='Drop path rate (default: 0.1)')

    # Optimizer parameters
    parser.add_argument('--clip_grad', type=float, default=None, metavar='NORM',
                        help='Clip gradient norm (default: None, no clipping)')
    decay_options = parser.add_mutually_exclusive_group()
    decay_options.add_argument('--normalized_weight_decay', type=float, default=1e-4,
                               help='normalized AdamW weight decay (default: 1e-4)')
    decay_options.add_argument('--weight_decay', type=float,
                               help='direct override of the PyTorch AdamW weight_decay coefficient')
    parser.add_argument('--sync_bn', action='store_true', default=False,
                        help='convert bn to sync_bn')

    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='absolute learning rate (default: 0.001 if --blr is omitted)')
    parser.add_argument('--blr', type=float, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')

    parser.add_argument('--min_lr', type=float, default=1e-6, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')

    parser.add_argument('--warmup_epochs', type=int, default=5, metavar='N',
                        help='epochs to warmup LR')

    # Finetuning params
    parser.add_argument('--pretrain', default='',
                        help='Load pertrain from checkpoint')

    # Dataset parameters
    parser.add_argument('--dataset', default='megnet', type=str,
                        help='dataset')
    parser.add_argument('--data_path', default=str(DEFAULT_DATA), type=str,
                        help='dataset path')
    parser.add_argument('--ratio_train_val_test', default=None, type=float, nargs='+',
                        help='train val test dataset split ratio')
    parser.add_argument('--n_train_val_test', default=None, type=int, nargs='+',
                        help='train val test dataset split num')
    
    parser.add_argument('--split_file', type=Path,
                        help='NIST benchmark ZIP or a JSON file of material IDs')
    parser.add_argument('--split_seed', default=MP2018_SEED, type=int,
                        help='Seed for index splits when a split file is absent')

    # Training parameters
    parser.add_argument('--output_dir', default='./output_dir',
                        help='path where to save, empty for no saving')
    parser.add_argument('--save_interval', default=10, type=int,
                        help='checkpoint saving interval')
    parser.add_argument('--log_dir', default='./log_dir',
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true',
                        help='Perform evaluation only')
    parser.add_argument('--dist_eval', action='store_true', default=False,
                        help='Enabling distributed evaluation (recommended during training for faster monitor')
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=False)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    return parser


def main(args):
    #G 判断是否启用分布式训练
    misc.init_distributed_mode(args)

    eff_batch_size = args.batch_size * misc.get_world_size()
    if args.lr is None:
        args.lr = PAPER_LR if args.blr is None else args.blr * eff_batch_size / 256

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    if args.dataset != "megnet" or args.inputs != ["graph", "line_graph"]:
        raise ValueError("Use --dataset megnet and --inputs graph line_graph for the crystal JSON format")
    train_dataset, val_dataset, test_dataset = get_dataset(
        args.data_path,
        targets=args.targets,
        split_file=args.split_file,
        ratios=args.ratio_train_val_test,
        counts=args.n_train_val_test,
        seed=args.split_seed,
    )
    mae_unit = " eV/atom" if args.targets == ["e_form"] else ""
    print(f"Train/val/test: {len(train_dataset)}/{len(val_dataset)}/{len(test_dataset)}")

    global_rank = misc.get_rank()   #G 修改bug,提前定义global_rank
    if args.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        train_sampler = torch.utils.data.DistributedSampler(
            train_dataset, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        print("Sampler_train = %s" % str(train_sampler))
        evenly_sharded = len(val_dataset) % num_tasks == len(test_dataset) % num_tasks == 0
        if args.dist_eval and evenly_sharded:
            val_sampler = torch.utils.data.DistributedSampler(
                val_dataset, num_replicas=num_tasks, rank=global_rank, shuffle=False)
            test_sampler = torch.utils.data.DistributedSampler(
                test_dataset, num_replicas=num_tasks, rank=global_rank, shuffle=False)
        else:
            if args.dist_eval:
                print("Evaluating the full split on each rank to avoid sampler padding.")
            val_sampler = torch.utils.data.SequentialSampler(val_dataset)
            test_sampler = torch.utils.data.SequentialSampler(test_dataset)
    else:
        train_sampler = torch.utils.data.RandomSampler(train_dataset)
        val_sampler = torch.utils.data.SequentialSampler(val_dataset)
        test_sampler = torch.utils.data.SequentialSampler(test_dataset)

    if global_rank == 0 and args.log_dir is not None and not args.eval:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    if args.output_dir and misc.is_main_process():
        if log_writer is not None:
            log_writer.flush()
        logfile = 'log_' + time.strftime('%Y%m%d_%H%M',time.localtime()) + '.txt'
        with open(os.path.join(args.output_dir, logfile), mode="a", encoding="utf-8") as f:
            f.write(json.dumps(vars(args)) + "\n")

    #G 构建Dataloader
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, sampler=train_sampler,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
        collate_fn=train_dataset.collect(),
    )
    val_dataloader = None if val_dataset is None else torch.utils.data.DataLoader(
        val_dataset, sampler=val_sampler,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
        collate_fn=val_dataset.collect(),
    )
    test_dataloader = None if test_dataset is None else torch.utils.data.DataLoader(
        test_dataset, sampler=test_sampler,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
        collate_fn=test_dataset.collect(),
    )

    #G 创建模型
    model = Crysformer(
        targets=args.targets,
        depth=args.depth,
        edge_input_dim=args.edge_input_dim,
        triplet_input_dim=args.triplet_input_dim,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
    )

    if args.pretrain and not args.eval:
        checkpoint = torch.load(args.pretrain, map_location='cpu')

        print("Load pre-trained checkpoint from: %s" % args.pretrain)
        checkpoint_model = checkpoint['model']
        state_dict = model.state_dict()
        for k in ['head.weight', 'head.bias', 'regression_head.3.weight', 'regression_head.3.bias']:
            if k in checkpoint_model and (k not in state_dict or checkpoint_model[k].shape != state_dict[k].shape):
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]

        # load pre-trained model
        msg = model.load_state_dict(checkpoint_model, strict=False)
        print(msg)


    if args.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.to(device)

    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Model = %s" % str(model_without_ddp))
    print('number of params (M): %.2f' % (n_parameters / 1.e6))

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module

    decay = args.weight_decay
    if decay is None:
        decay = 0.0
        if not args.eval:
            total_steps = args.epochs * len(train_dataloader)
            decay = normalized_adamw_decay(args.normalized_weight_decay, args.lr, total_steps)
            print(f"normalized weight decay: {args.normalized_weight_decay:.6g}")
    if not args.eval:
        print(f"AdamW weight_decay: {decay:.8g}")
    param_groups = add_weight_decay(model_without_ddp, decay)
    group_decays = [group["weight_decay"] for group in param_groups]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.999))
    loss_scaler = NativeScaler()

    criterion = torch.nn.MSELoss()

    print("criterion = %s" % str(criterion))

    misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)
    if args.resume and not args.eval and args.weight_decay is None:
        for group, group_decay in zip(optimizer.param_groups, group_decays):
            group["weight_decay"] = group_decay

    if args.eval:   #G(!) 应该传入test_dataloader,而不是val_dataloader
        test_stats = evaluate(test_dataloader, model, device, amp=False)
        print(f"MAE of the network on the {len(test_dataset)} test crystals: {test_stats['mae']:.6f}{mae_unit}")
        print(f"MSE of the network on the {len(test_dataset)} test crystals: {test_stats['mse']:.3f}")
        exit(0)

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    min_mae = 10.0
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            train_dataloader.sampler.set_epoch(epoch)
        train_stats = train_one_epoch(
            model, criterion, train_dataloader,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad,
            log_writer=log_writer,
            amp=False,
            args=args
        )
        if args.output_dir and (epoch % args.save_interval == 0 or epoch == args.epochs-1):
            misc.save_model(
                args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                loss_scaler=loss_scaler, epoch=epoch)

        #G 每个epoch后验证
        val_stats = evaluate(val_dataloader, model, device, amp=False)
        print(f"MAE of the network on the {len(val_dataset)} validation crystals: {val_stats['mae']:.3f}")
        print(f"MSE of the network on the {len(val_dataset)} validation crystals: {val_stats['mse']:.3f}")
        min_mae = min(min_mae, val_stats["mae"])
        print(f'Min MAE: {min_mae:.3f}')

        #G 写TensorBoard和文本日志
        if log_writer is not None:
            log_writer.add_scalar('perf/val_mae', val_stats['mae'], epoch)
            log_writer.add_scalar('perf/val_mse', val_stats['mse'], epoch)
            log_writer.add_scalar('perf/val_loss', val_stats['loss'], epoch)

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        **{f'val_{k}': v for k, v in val_stats.items()},
                        'epoch': epoch,
                        'n_parameters': n_parameters}

        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, logfile), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    test_stats = evaluate(test_dataloader, model, device, amp=False)
    print(f"MAE of the network on the {len(test_dataset)} test crystals: {test_stats['mae']:.6f}{mae_unit}")
    print(f"MSE of the network on the {len(test_dataset)} test crystals: {test_stats['mse']:.3f}")
    log_stats = {**{f'test_{k}': v for k, v in test_stats.items()}}
    if args.output_dir and misc.is_main_process():
        if log_writer is not None:
            log_writer.flush()
        with open(os.path.join(args.output_dir, logfile), mode="a", encoding="utf-8") as f:
            f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    parser = get_args_parser()
    args = parser.parse_args()
    if args.eval and not args.resume:
        parser.error("--eval requires a checkpoint via --resume")
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
