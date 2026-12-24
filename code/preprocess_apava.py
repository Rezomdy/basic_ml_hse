import os, glob, re
import numpy as np
from scipy.io import loadmat

RAW = 'dataset/APAVA_raw'
OUT = 'dataset/APAVA'
WIN, STRIDE = 256, 128
os.makedirs(f'{OUT}/Feature', exist_ok=True)
os.makedirs(f'{OUT}/Label', exist_ok=True)

labels = []
for f in sorted(glob.glob(f'{RAW}/preproctrials*.mat')):
    subj = int(re.search(r'preproctrials(\d+)', f).group(1))
    m = loadmat(f, squeeze_me=False)
    d = m['data'][0, 0]
    trials = np.atleast_1d(d['trial'].squeeze())

    windows = []
    for tr in trials:
        tr = np.asarray(tr, dtype=np.float32)
        for start in range(0, 1280 - WIN + 1, STRIDE):
            windows.append(tr[:, start:start+WIN].T)
    X = np.stack(windows, axis=0)
    np.save(f'{OUT}/Feature/subject_{subj:02d}_data.npy', X)

    label = 1 if subj <= 12 else 0
    labels.append([label, subj])
    print(f'subj{subj:02d}: X={X.shape}, label={label}')

np.save(f'{OUT}/Label/label.npy', np.array(labels, dtype=np.int64))
print(f'\nSaved {len(labels)} subjects, total windows = {sum(len(np.load(f)) for f in glob.glob(f"{OUT}/Feature/*.npy"))}')
