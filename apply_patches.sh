#!/bin/bash
set -e

if [ ! -f main.py ] || [ ! -f model.py ]; then
    echo "❌ Ошибка: запустите скрипт из корня EdgeMTSC-master/ (там, где main.py, model.py)"
    exit 1
fi

if [ -f .patched ]; then
    echo "⚠️  Патчи уже применены ранее (.patched существует)."
    echo "    Чтобы применить заново: rm .patched model.py.orig main.py.orig"
    exit 0
fi

echo "📦 Бэкап оригиналов..."
cp model.py model.py.orig
cp main.py  main.py.orig
echo "   → model.py.orig, main.py.orig"

echo ""
echo "🔧 Патч 1/3: model.py (флаги use_imp / use_multiscale)..."
python - <<'PY'
import sys

path = 'model.py'
with open(path, 'r', encoding='utf-8', newline='') as f:
    s = f.read()

patches_applied = 0
patches_skipped = 0
patches_failed = []

def replace(old, new, name):
    global s, patches_applied, patches_skipped
    if new.split('\n')[0].strip() and new.split('\n')[0].strip() in s and old not in s:
        print(f"   ⏭  {name}: уже применён")
        patches_skipped += 1
        return
    if old not in s:
        patches_failed.append(name)
        print(f"   ❌ {name}: паттерн не найден")
        return
    s = s.replace(old, new, 1)
    patches_applied += 1
    print(f"   ✅ {name}")


replace(
"""    def __init__(self, in_channels: int, kernel_size: int):
        super().__init__()
        self.kn = kernel_size
""",
"""    def __init__(self, in_channels: int, kernel_size: int, use_multiscale: bool = True):
        super().__init__()
        self.kn = kernel_size
        self.use_multiscale = use_multiscale
""",
"LKB.__init__ + use_multiscale"
)


replace(
"""        out = self.origin_bn(self.lk_origin(x))
        for k, r in zip(self.kernel_sizes, self.dilates):
            conv = self.__getattr__('dil_conv_k{}_{}'.format(k, r))
            bn = self.__getattr__('dil_bn_k{}_{}'.format(k, r))
            out = out + bn(conv(x))
        return out + x
""",
"""        out = self.origin_bn(self.lk_origin(x))
        if self.use_multiscale:
            for k, r in zip(self.kernel_sizes, self.dilates):
                conv = self.__getattr__('dil_conv_k{}_{}'.format(k, r))
                bn = self.__getattr__('dil_bn_k{}_{}'.format(k, r))
                out = out + bn(conv(x))
        return out + x
""",
"LKB.forward guard use_multiscale"
)


replace(
"""        if self.model is None:
            origin_k, origin_b = fuse_bn(self.lk_origin, self.origin_bn)
            for k, r in zip(self.kernel_sizes, self.dilates):
                conv = self.__getattr__('dil_conv_k{}_{}'.format(k, r))
                bn = self.__getattr__('dil_bn_k{}_{}'.format(k, r))
                branch_k, branch_b = fuse_bn(conv, bn)
                equivalent_k = dilated_into_large_kernel(origin_k, branch_k, r, device)
                origin_k += equivalent_k
                origin_b += branch_b
            merged_conv = get_conv1d(origin_k.size(0), origin_k.size(0), origin_k.size(2), stride=1,
                                     padding=origin_k.size(2) // 2, dilation=1, groups=origin_k.size(0), bias=True)
""",
"""        if self.model is None:
            origin_k, origin_b = fuse_bn(self.lk_origin, self.origin_bn)
            if self.use_multiscale:
                for k, r in zip(self.kernel_sizes, self.dilates):
                    conv = self.__getattr__('dil_conv_k{}_{}'.format(k, r))
                    bn = self.__getattr__('dil_bn_k{}_{}'.format(k, r))
                    branch_k, branch_b = fuse_bn(conv, bn)
                    equivalent_k = dilated_into_large_kernel(origin_k, branch_k, r, device)
                    origin_k += equivalent_k
                    origin_b += branch_b
            merged_conv = get_conv1d(origin_k.size(0), origin_k.size(0), origin_k.size(2), stride=1,
                                     padding=origin_k.size(2) // 2, dilation=1, groups=origin_k.size(0), bias=True)
""",
"LKB.merge guard use_multiscale"
)


replace(
"""            _k2r = {}
            for k, r in zip(self.kernel_sizes, self.dilates):
                if k in _k2r:
                    if r not in _k2r[k]:
                        _k2r[k].append(r)
                    else:
                        continue
                else:
                    _k2r[k] = [r]
                self.__delattr__('dil_conv_k{}_{}'.format(k, r))
                self.__delattr__('dil_bn_k{}_{}'.format(k, r))
""",
"""            if self.use_multiscale:
                _k2r = {}
                for k, r in zip(self.kernel_sizes, self.dilates):
                    if k in _k2r:
                        if r not in _k2r[k]:
                            _k2r[k].append(r)
                        else:
                            continue
                    else:
                        _k2r[k] = [r]
                    self.__delattr__('dil_conv_k{}_{}'.format(k, r))
                    self.__delattr__('dil_bn_k{}_{}'.format(k, r))
""",
"LKB.merge __delattr__ guard"
)


replace(
"""    def __init__(self, in_channels: int, hidden_channels: int, seq_len: int):
        super().__init__()
        self.seq_len = seq_len

        self.up_sample = ConvBlock(in_channels, hidden_channels)
        self.depth = SKB(hidden_channels)

        self.input_adj = weight_norm(nn.Linear(hidden_channels, hidden_channels, bias=False))
        self.bn1 = nn.BatchNorm1d(seq_len)
        self.actv1 = nn.ReLU()

        self.actv2 = nn.ReLU()

    def forward(self, x):
        # [B, C, L]
        x = self.up_sample(x)

        _x = x.transpose(-1, -2)
        x = self.actv1(self.bn1(self.input_adj(_x) + _x).transpose(-1, -2))
        out2 = self.depth(x)
        return self.actv2(out2)
""",
"""    def __init__(self, in_channels: int, hidden_channels: int, seq_len: int, use_imp: bool = True):
        super().__init__()
        self.seq_len = seq_len
        self.use_imp = use_imp

        self.up_sample = ConvBlock(in_channels, hidden_channels)
        self.depth = SKB(hidden_channels)

        if use_imp:
            self.input_adj = weight_norm(nn.Linear(hidden_channels, hidden_channels, bias=False))
            self.bn1 = nn.BatchNorm1d(seq_len)

        self.actv1 = nn.ReLU()

        self.actv2 = nn.ReLU()

    def forward(self, x):
        # [B, C, L]
        x = self.up_sample(x)

        if self.use_imp:
            _x = x.transpose(-1, -2)
            x = self.actv1(self.bn1(self.input_adj(_x) + _x).transpose(-1, -2))
        out2 = self.depth(x)
        return self.actv2(out2)
""",
"IMP_SKB use_imp"
)


replace(
"""    def __init__(self, in_channels: int, hidden_channels: int, widthwise_kernel_size: int, seq_len: int):
        super().__init__()
        self.seq_len = seq_len
        self.in_channels = in_channels

        self.up_sample = ConvBlock(in_channels, hidden_channels)
        self.width = LKB(hidden_channels, widthwise_kernel_size)

        self.input_adj = weight_norm(nn.Linear(hidden_channels, hidden_channels, bias=False))
        self.bn1 = nn.BatchNorm1d(seq_len)
        self.actv1 = nn.ReLU()

        self.actv2 = nn.ReLU()

    def forward(self, x):
        x = self.up_sample(x)
        _x = x.transpose(-1, -2)
        x = self.actv1(self.bn1(self.input_adj(_x) + _x).transpose(-1, -2))
        out1 = self.width(x)

        return self.actv2(out1 + x)
""",
"""    def __init__(self, in_channels: int, hidden_channels: int, widthwise_kernel_size: int, seq_len: int,
                 use_imp: bool = True, use_multiscale: bool = True):
        super().__init__()
        self.seq_len = seq_len
        self.in_channels = in_channels
        self.use_imp = use_imp

        self.up_sample = ConvBlock(in_channels, hidden_channels)
        self.width = LKB(hidden_channels, widthwise_kernel_size, use_multiscale=use_multiscale)

        if use_imp:
            self.input_adj = weight_norm(nn.Linear(hidden_channels, hidden_channels, bias=False))
            self.bn1 = nn.BatchNorm1d(seq_len)
        self.actv1 = nn.ReLU()

        self.actv2 = nn.ReLU()

    def forward(self, x):
        x = self.up_sample(x)
        if self.use_imp:
            _x = x.transpose(-1, -2)
            x = self.actv1(self.bn1(self.input_adj(_x) + _x).transpose(-1, -2))
        out1 = self.width(x)

        return self.actv2(out1 + x)
""",
"IMP_LKB use_imp + use_multiscale"
)


replace(
"""    def __init__(self, seq_len, in_channels, num_classes, dropout,
                 widthwise_kernel_size, hidden_channels=[256, 64],
                 cls_type="all", **kwargs):
        super().__init__()
        self.deploy = False
        self.widthwise_kernel_size = widthwise_kernel_size
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.dropout = dropout

        self.hidden_channels = [in_channels] + hidden_channels

        self.b0 = IMP_SKB(in_channels, 256, seq_len)
        self.b1 = IMP_LKB(256, 64, widthwise_kernel_size, seq_len)
""",
"""    def __init__(self, seq_len, in_channels, num_classes, dropout,
                 widthwise_kernel_size, hidden_channels=[256, 64],
                 cls_type="all", use_imp=True, use_multiscale=True, **kwargs):
        super().__init__()
        self.deploy = False
        self.widthwise_kernel_size = widthwise_kernel_size
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.dropout = dropout
        self.use_imp = use_imp
        self.use_multiscale = use_multiscale

        self.hidden_channels = [in_channels] + hidden_channels

        self.b0 = IMP_SKB(in_channels, 256, seq_len, use_imp=use_imp)
        self.b1 = IMP_LKB(256, 64, widthwise_kernel_size, seq_len,
                          use_imp=use_imp, use_multiscale=use_multiscale)
""",
"EdgeMTSC.__init__ проброс флагов"
)

with open(path, 'w', encoding='utf-8', newline='') as f:
    f.write(s)

print(f"\n   Итого: применено {patches_applied}, пропущено {patches_skipped}, провалено {len(patches_failed)}")
if patches_failed:
    print(f"   ⚠️  Не найдены паттерны: {patches_failed}")
    print("   Проверьте вручную — возможно, версия model.py отличается от ожидаемой.")
    sys.exit(1)
PY

echo ""
echo "🔧 Патч 2/3: baselines.py (1D-CNN baseline)..."
cat > baselines.py <<'PYEOF'
import torch
import torch.nn as nn


class CNN1D(nn.Module):





    def __init__(self, seq_len, in_channels, num_classes, dropout=0.2, **kwargs):
        super().__init__()
        n_cls = sum(num_classes) if isinstance(num_classes, (list, tuple)) else num_classes

        def block(cin, cout, k=5):
            return nn.Sequential(
                nn.Conv1d(cin, cout, kernel_size=k, padding=k // 2, bias=False),
                nn.BatchNorm1d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=2, ceil_mode=True),
            )

        self.features = nn.Sequential(
            block(in_channels, 64),
            block(64, 128),
            block(128, 128),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, n_cls),
        )

    def forward(self, x):
        return self.head(self.features(x))
PYEOF
echo "   ✅ baselines.py создан"

echo ""
echo "🔧 Патч 3/3: main.py (seed, флаги, n_params, baseline, best.pth)..."
python - <<'PY'
import sys

path = 'main.py'
with open(path, 'r', encoding='utf-8', newline='') as f:
    s = f.read()

patches_applied = 0
patches_failed = []

def replace(old, new, name):
    global s, patches_applied
    if old not in s:
        patches_failed.append(name)
        print(f"   ❌ {name}: паттерн не найден")
        return
    s = s.replace(old, new, 1)
    patches_applied += 1
    print(f"   ✅ {name}")


replace(
"""from utils import ensure_dir, get_logger
from model import EdgeMTSC
""",
"""from utils import ensure_dir, get_logger, get_n_params
from model import EdgeMTSC
from baselines import CNN1D
""",
"импорт CNN1D + get_n_params"
)


replace(
"""    arg_parser.add_argument('--dropout', default=0.2, type=float)
""",
"""    arg_parser.add_argument('--dropout', default=0.2, type=float)
    arg_parser.add_argument('--model', default='edgemtsc', type=str, choices=['edgemtsc', 'cnn'])
    arg_parser.add_argument('--no-imp', action='store_true', help='отключить межканальные связи')
    arg_parser.add_argument('--no-multiscale', action='store_true', help='отключить дилатированные ветки в LKB')
""",
"аргументы --model, --no-imp, --no-multiscale"
)


replace(
"""    set_seed(42)
""",
"""    set_seed(args.seed)
""",
"set_seed(args.seed)"
)


replace(
"""def get_model(args, dataset_config, logger):
    model_config = dict(
        num_classes=dataset_config['num_classes'],
        seq_len=dataset_config['seq_length'],
        in_channels=dataset_config['input_size'],
        dropout=0.2,
        widthwise_kernel_size=13,
        cls_type="all",
        hidden_channels=[256, 64],
    )

    if args.ablation == 'EdgeMTSC#K=5':
        model_config['widthwise_kernel_size'] = 5
        model = EdgeMTSC(**model_config)

    if args.ablation == 'EdgeMTSC#K=7':
        model_config['widthwise_kernel_size'] = 7
        model = EdgeMTSC(**model_config)

    if args.ablation == 'EdgeMTSC#K=9':
        model_config['widthwise_kernel_size'] = 9
        model = EdgeMTSC(**model_config)

    if args.ablation == 'EdgeMTSC#K=11':
        model_config['widthwise_kernel_size'] = 11
        model = EdgeMTSC(**model_config)

    if args.ablation == 'EdgeMTSC#K=13':
        model = EdgeMTSC(**model_config)

    if args.ablation == 'EdgeMTSC#K=15':
        model_config['widthwise_kernel_size'] = 15
        model = EdgeMTSC(**model_config)

    if args.ablation == 'EdgeMTSC#K=17':
        model_config['widthwise_kernel_size'] = 17
        model = EdgeMTSC(**model_config)

    if args.ablation == 'EdgeMTSC#K=47':
        model_config['widthwise_kernel_size'] = 47
        model = EdgeMTSC(**model_config)

    logger.info(model_config)
    return model
""",
"""def get_model(args, dataset_config, logger):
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
""",
"get_model: baseline + флаги + n_params"
)


replace(
"""    model.eval().merge(device)
    logger.info("After SRP")
    model = valid_epoch(valid_dataloader=valid_dataloader, device=device, model=model,
                        optimizer=optimizer, num_iter=num_iter, logger=logger, loss_func=loss_func,
                        metrics_func=metrics_func)
""",
"""    best_path = osp.join(exp_dir, f"{args.dataset}-best.pth")
    if osp.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
        logger.info(f"Loaded best checkpoint: {best_path}")

    model.eval()
    if hasattr(model, 'merge'):
        model.merge(device)
        logger.info("After SRP")

    model = valid_epoch(valid_dataloader=valid_dataloader, device=device, model=model,
                        optimizer=optimizer, num_iter=num_iter, logger=logger, loss_func=loss_func,
                        metrics_func=metrics_func)
""",
"best.pth + merge guard"
)

with open(path, 'w', encoding='utf-8', newline='') as f:
    f.write(s)

print(f"\n   Итого: применено {patches_applied}, провалено {len(patches_failed)}")
if patches_failed:
    print(f"   ⚠️  Не найдены паттерны: {patches_failed}")
    print("   Проверьте main.py вручную.")
    sys.exit(1)
PY

echo ""
echo "🔍 Верификация..."
python - <<'PY'
import sys

try:
    from model import EdgeMTSC
    from baselines import CNN1D
    from utils import get_n_params
except Exception as e:
    print(f"   ❌ Импорт не удался: {e}")
    sys.exit(1)

configs = [
    ('EdgeMTSC full K=13',   EdgeMTSC, dict(seq_len=144, in_channels=9, num_classes=[25], dropout=0.2, widthwise_kernel_size=13)),
    ('EdgeMTSC no_imp',      EdgeMTSC, dict(seq_len=144, in_channels=9, num_classes=[25], dropout=0.2, widthwise_kernel_size=13, use_imp=False)),
    ('EdgeMTSC no_multiscale', EdgeMTSC, dict(seq_len=144, in_channels=9, num_classes=[25], dropout=0.2, widthwise_kernel_size=13, use_multiscale=False)),
    ('EdgeMTSC K=5',         EdgeMTSC, dict(seq_len=144, in_channels=9, num_classes=[25], dropout=0.2, widthwise_kernel_size=5)),
    ('CNN1D',                CNN1D,    dict(seq_len=144, in_channels=9, num_classes=[25], dropout=0.2)),
]

print("   n_params:")
for name, cls, kw in configs:
    try:
        m = cls(**kw)
        print(f"     {name:25s}: {get_n_params(m):>8,}")
    except Exception as e:
        print(f"     {name:25s}: ❌ {e}")
        sys.exit(1)


import torch
x = torch.randn(2, 9, 144)
for name, cls, kw in configs:
    m = cls(**kw).eval()
    with torch.no_grad():
        out = m(x)
    assert out.shape == (2, 25), f"{name}: expected (2,25), got {out.shape}"
print("   ✅ forward всех 5 конфигураций OK")
PY

touch .patched
echo ""
echo "✅ Все патчи применены."
echo "   Бэкапы: model.py.orig, main.py.orig"
echo "   Откат:  rm .patched && mv model.py.orig model.py && mv main.py.orig main.py && rm baselines.py"
echo ""
echo "Следующий шаг: smoke-тест"
echo "  python main.py --dataset ArticularyWordRecognition --ablation EdgeMTSC#K=13 \\"
echo "      --no-imp --epochs 1 --if-valid 1 2>&1 | tail -5"
echo "  python main.py --dataset ArticularyWordRecognition --model cnn \\"
echo "      --epochs 1 --if-valid 1 2>&1 | tail -5"