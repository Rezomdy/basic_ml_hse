#!/bin/bash
set -e

if [ -f .fixed_no_multiscale ]; then
    echo "⚠️  Уже применено (.fixed_no_multiscale существует)"
    exit 0
fi

cp model.py model.py.pre_fix

python - <<'PY'
import sys

path = 'model.py'
with open(path, 'r', encoding='utf-8', newline='') as f:
    s = f.read()

old = """        for k, r in zip(self.kernel_sizes, self.dilates):
            if not hasattr(self, 'dil_conv_k{}_{}'.format(k, r)):
                self.__setattr__('dil_conv_k{}_{}'.format(k, r),
                                 nn.Conv1d(in_channels=in_channels, out_channels=in_channels, kernel_size=k, stride=1,
                                           padding=(r * (k - 1) + 1) // 2, dilation=r, groups=in_channels, bias=False))
                self.__setattr__('dil_bn_k{}_{}'.format(k, r), nn.BatchNorm1d(in_channels))
"""

new = """        if use_multiscale:
            for k, r in zip(self.kernel_sizes, self.dilates):
                if not hasattr(self, 'dil_conv_k{}_{}'.format(k, r)):
                    self.__setattr__('dil_conv_k{}_{}'.format(k, r),
                                     nn.Conv1d(in_channels=in_channels, out_channels=in_channels, kernel_size=k, stride=1,
                                               padding=(r * (k - 1) + 1) // 2, dilation=r, groups=in_channels, bias=False))
                    self.__setattr__('dil_bn_k{}_{}'.format(k, r), nn.BatchNorm1d(in_channels))
"""

if old not in s:
    print("❌ Паттерн не найден. Возможно, патч уже применён или версия другая.")
    sys.exit(1)

s = s.replace(old, new, 1)
with open(path, 'w', encoding='utf-8', newline='') as f:
    f.write(s)
print("✅ Патч применён: дилатированные слои создаются только при use_multiscale=True")
PY

python - <<'PY'
from model import EdgeMTSC
from utils import get_n_params

full = EdgeMTSC(seq_len=144, in_channels=9, num_classes=[25], dropout=0.2, widthwise_kernel_size=13)
no_ms = EdgeMTSC(seq_len=144, in_channels=9, num_classes=[25], dropout=0.2, widthwise_kernel_size=13, use_multiscale=False)

f = get_n_params(full)
n = get_n_params(no_ms)
print(f"   full K=13:        {f:>8,} params")
print(f"   no_multiscale:    {n:>8,} params")
print(f"   delta:            {f-n:>8,}  ({100*(f-n)/f:.1f}%)")

assert n < f, "❌ no_multiscale должен быть меньше"
print("   ✅ ok")
PY

touch .fixed_no_multiscale
echo ""
echo "✅ Готово."
echo "   Откат: rm .fixed_no_multiscale && mv model.py.pre_fix model.py"