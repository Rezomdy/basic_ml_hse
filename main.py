import os.path as osp
import sys
import json
import random
import argparse
from datetime import datetime
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import warnings
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score)

warnings.filterwarnings(action='ignore')

from conf import UCR_UEA_MULTIVARIATE_NVARS, UCR_UEA_MULTIVARIATE_LABELS, UCR_UEA_MULTIVARIATE_SEQ_LENGTH
from dataloaders import UCRUEAMultivariateDataset, ucr_uea_multivariate_npy_loader
from utils import ensure_dir, get_logger, get_n_params
from model import EdgeMTSC
from baselines import CNN1D


def load_multivariate_dataloaders(args):
    ds = args.dataset
    in_channel_size = UCR_UEA_MULTIVARIATE_NVARS[ds]
    num_classes = UCR_UEA_MULTIVARIATE_LABELS[ds]
    seq_length = UCR_UEA_MULTIVARIATE_SEQ_LENGTH[ds]

    data = ucr_uea_multivariate_npy_loader(
        args.dataset,
        valid_ratio=0.2 if args.if_valid else 0
    )

    train_size = data['train_data'].shape[0] if data['train_data'].shape[0] % args.batch_size != 1 else \
    data['train_data'].shape[0] - 1
    valid_size = len(data['val_data']) if args.if_valid else 0
    test_size = len(data['test_data'])

    train_dataloader = DataLoader(
        UCRUEAMultivariateDataset(
            data=data['train_data'][:train_size, :], label=data['train_label'][:train_size]
        ),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    if args.if_valid:
        valid_dataloader = DataLoader(
            UCRUEAMultivariateDataset(
                data=data['val_data'][:valid_size, :], label=data['val_label'][:valid_size]
            ),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
    else:
        valid_dataloader = None

    test_dataloader = DataLoader(
        UCRUEAMultivariateDataset(
            data=data['test_data'][:test_size, :], label=data['test_label'][:test_size]
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )



    dataset_config = dict(
        num_classes=num_classes,
        input_size=in_channel_size,
        train_size=train_size,
        valid_size=valid_size,
        test_size=test_size,
        seq_length=seq_length,
    )

    return train_dataloader, valid_dataloader, test_dataloader, dataset_config


def get_logger_checkpoint_dir_timestamp(args):
    timestamp = datetime.now().timestamp()
    experiment_name = f'{args.ablation}-{timestamp}'
    experiment_dir = osp.join(args.checkpoint_dir, experiment_name)
    ensure_dir(experiment_dir)

    log_file = osp.join(experiment_dir, f'{timestamp}.log')
    logger = get_logger(input_file=log_file, name=experiment_name + "_" + str(timestamp))
    return logger, experiment_dir, timestamp


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_model(args, dataset_config, logger):
    model_config = dict(
        num_classes=dataset_config['num_classes'],
        seq_len=dataset_config['seq_length'],
        in_channels=dataset_config['input_size'],
        dropout=0.2,
        widthwise_kernel_size=13,
        cls_type="all",
        hidden_channels=[256, 64],
    )

    if args.model == 'cnn':
        model = CNN1D(
            seq_len=model_config['seq_len'],
            in_channels=model_config['in_channels'],
            num_classes=model_config['num_classes'],
            dropout=model_config['dropout'],
        )
        logger.info({'model': 'CNN1D', **model_config})
        logger.info(f"n_params: {get_n_params(model):,}")
        return model

    if args.ablation.startswith('EdgeMTSC#K='):
        try:
            K = int(args.ablation.split('=')[-1])
        except ValueError:
            raise ValueError(f'Cannot parse K from ablation: {args.ablation}')
        model_config['widthwise_kernel_size'] = K
    else:
        raise ValueError(f'Unknown ablation: {args.ablation}')

    model_config['use_imp'] = not args.no_imp
    model_config['use_multiscale'] = not args.no_multiscale

    model = EdgeMTSC(**model_config)
    logger.info(model_config)
    logger.info(f"n_params: {get_n_params(model):,}")
    return model


def log_information(logger, result_dict, **kwargs):
    logging_info = dict(**kwargs, **{key: np.round(np.mean(value), 4) for key, value in result_dict.items()})
    logger.info(json.dumps(logging_info))


def calc_loss(loss_func, metrics_func, output, target):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Loss = loss_func(input=output, target=target.to(torch.int64))
        metrics = {'loss': Loss.item()}

        true_array = target.detach().numpy()
        prob_array = nn.functional.softmax(output, dim=1).cpu().detach().numpy().reshape(true_array.shape[0], -1)
        pred_array = np.argmax(prob_array, axis=1)

        for key, func in metrics_func.items():
            __value = func(true_array, pred_array)
            metrics[key] = __value
        return Loss, metrics


def train_epoch(train_dataloader, device, model, optimizer, num_iter, logger, loss_func, metrics_func, **kwargs):
    for idx, batch in enumerate(train_dataloader):
        X = batch['X'].to(device)
        y = batch['y']
        output = model(X)

        optimizer.zero_grad()

        _loss, _metrics = calc_loss(loss_func, metrics_func,
                                    output=output.cpu(), target=y.type(torch.LongTensor))

        _loss.backward()
        optimizer.step()
    return model


def valid_epoch(valid_dataloader, device, model, loss_func, metrics_func, num_iter, logger, **kwargs):
    predictions = []
    ground_truths = []
    with torch.no_grad():
        for idx, batch in enumerate(valid_dataloader):
            X = batch['X'].to(device)
            y = batch['y']
            output = model(X)

            predictions.append(output)
            ground_truths.append(y)

    predictions = torch.concat(predictions, dim=0)
    ground_truths = torch.concat(ground_truths, dim=0)

    _loss, _metrics = calc_loss(loss_func, metrics_func,
                                output=predictions.cpu(), target=ground_truths.type(torch.LongTensor))

    log_information(logger, _metrics, round=kwargs.get('phase', 'valid-iter'), idx=num_iter)
    return model, _metrics


def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument('--ablation', default='EdgeMTSC#K=5', type=str)
    arg_parser.add_argument('--seed', default=1, type=int)


    arg_parser.add_argument('--dataset', default="ArticularyWordRecognition", type=str)
    arg_parser.add_argument('--if-valid', default=1, type=int, choices=[0, 1])


    arg_parser.add_argument('--num-workers', default=1, type=int)
    arg_parser.add_argument('--batch-size', default=16, type=int)


    arg_parser.add_argument('--dropout', default=0.2, type=float)
    arg_parser.add_argument('--model', default='edgemtsc', type=str, choices=['edgemtsc', 'cnn'])
    arg_parser.add_argument('--no-imp', action='store_true', help='отключить межканальные связи')
    arg_parser.add_argument('--no-multiscale', action='store_true', help='отключить дилатированные ветки в LKB')


    arg_parser.add_argument('--epochs', default=200, type=int)
    arg_parser.add_argument('--checkpoint-dir', default='checkpoints', type=str)
    arg_parser.add_argument('--device', default='cuda:0', type=str)

    args = arg_parser.parse_args()

    logger, exp_dir, timestamp = get_logger_checkpoint_dir_timestamp(args)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(timestamp)
    if not sys.platform.startswith('linux'):
        args.num_workers = 0
    set_seed(args.seed)

    train_dataloader, valid_dataloader, test_dataloader, dataset_config = load_multivariate_dataloaders(args)
    model = get_model(args, dataset_config, logger)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
    loss_func = nn.CrossEntropyLoss()

    metrics_func = {}
    metrics_func['acc'] = accuracy_score
    metrics_func['bacc'] = balanced_accuracy_score
    metrics_func['f1_macro'] = partial(f1_score, zero_division=1.0, average='macro')
    metrics_func['f1_micro'] = partial(f1_score, zero_division=1.0, average='micro')
    metrics_func['prec_macro'] = partial(precision_score, average='macro')
    metrics_func['prec_micro'] = partial(precision_score, average='micro')
    metrics_func['rec_macro'] = partial(recall_score, average='macro')
    metrics_func['rec_micro'] = partial(recall_score, average='micro')

    num_iter = 0

    logger.info(f"Start training Task#{args.dataset}")
    model.to(device)
    max_acc = -1.
    for e in range(args.epochs):
        model.train()
        model = train_epoch(train_dataloader=train_dataloader, device=device, model=model, optimizer=optimizer,
                            num_iter=num_iter, logger=logger, loss_func=loss_func, metrics_func=metrics_func)
        num_iter += 1

        model.eval()
        if not args.if_valid:
            continue
        model, metrics = valid_epoch(valid_dataloader=valid_dataloader, device=device, model=model, optimizer=optimizer,
                            num_iter=num_iter, logger=logger, loss_func=loss_func, metrics_func=metrics_func)
        if max_acc < metrics['acc']:
            max_acc = metrics['acc']
            torch.save(model.state_dict(), osp.join(exp_dir, f"{args.dataset}-best.pth"))
        num_iter += 1

    best_path = osp.join(exp_dir, f"{args.dataset}-best.pth")
    if not args.if_valid:
        torch.save(model.state_dict(), best_path)
    if osp.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
        logger.info(f"Loaded best checkpoint: {best_path}")

    model.eval()
    if hasattr(model, 'merge'):
        model.merge(device)
        logger.info("After SRP")

    if args.if_valid:
        valid_epoch(valid_dataloader, device, model, loss_func, metrics_func, num_iter, logger)
    model, _ = valid_epoch(valid_dataloader=test_dataloader, phase="test-final", device=device, model=model,
                        optimizer=optimizer, num_iter=num_iter, logger=logger, loss_func=loss_func,
                        metrics_func=metrics_func)


if __name__ == '__main__':
    main()
