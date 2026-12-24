import ast
import csv
from pathlib import Path
import sys
import numpy as np
import torch
from model import EdgeMTSC


def checkpoints(root):
    series = root / 'results/extended_20261222'
    for weights in sorted((series / 'checkpoints').glob('*/*/*.pth')):
        tag = weights.parents[1].name
        yield weights, series / 'logs' / (tag + '.log')
    for weights in sorted((root / 'checkpoints').glob('*/*.pth')):
        yield weights, next(weights.parent.glob('*.log'))


def config(log):
    lines = log.read_text(encoding='utf8').splitlines()
    return ast.literal_eval(next(line for line in lines if line.startswith("{'")))


def compare(reference, merged, data, labels):
    max_error = 0.0
    changes = correct_ref = correct_merged = 0
    for start in range(0, len(data), 32):
        x = torch.as_tensor(data[start:start+32], dtype=torch.float32)
        y = torch.as_tensor(labels[start:start+32]).reshape(-1)
        before, after = reference(x), merged(x)
        torch.testing.assert_close(after, before, rtol=1e-5, atol=2e-5)
        max_error = max(max_error, (after-before).abs().max().item())
        p, q = before.argmax(1), after.argmax(1)
        changes += (p != q).sum().item()
        correct_ref += (p == y).sum().item()
        correct_merged += (q == y).sum().item()
    return len(data), max_error, changes, correct_ref, correct_merged


@torch.no_grad()
def main(root):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    series = root / 'results/extended_20261222'
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['checkpoint','dataset','split','n','max_abs_logit_error','class_changes','correct_before','correct_after'])
    jobs = list(checkpoints(root))
    count = differences = 0
    for ds in ['ArticularyWordRecognition', 'FaceDetection']:
        obj = np.load(series / f'{ds}_0.2.npy', allow_pickle=True).item()
        for weights, log in jobs:
            if weights.name != f'{ds}-best.pth':
                continue
            cfg = config(log)
            if cfg.get('model') == 'CNN1D':
                continue
            state = torch.load(weights, map_location='cpu', weights_only=True)
            reference = EdgeMTSC(**cfg).eval()
            reference.load_state_dict(state, strict=True)
            merged = EdgeMTSC(**cfg).eval()
            merged.load_state_dict(state, strict=True)
            merged.merge('cpu')
            merged.eval()
            count += 1
            for split in ['val','test']:
                metrics = compare(reference, merged, obj[split+'_data'], obj[split+'_label'])
                writer.writerow([weights.relative_to(root).as_posix(),ds,split,*metrics])
                sys.stdout.flush()
                differences += metrics[2]
        del obj
    if not count or differences:
        raise AssertionError(f'checkpoints={count}, class changes={differences}')


if __name__ == '__main__':
    main(Path(__file__).resolve().parent)
