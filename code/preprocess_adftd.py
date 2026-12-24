import os, glob, re
import numpy as np
import pandas as pd
import mne
from scipy.io import loadmat

RAW = 'dataset/ADFTD_raw'
OUT = 'dataset/ADFTD'
WIN, STRIDE = 256, 128
FS_TARGET = 256
L_FREQ, H_FREQ = 0.5, 45.0

os.makedirs(f'{OUT}/Feature', exist_ok=True)
os.makedirs(f'{OUT}/Label', exist_ok=True)
mne.set_log_level('ERROR')


ap_m = loadmat('dataset/APAVA_raw/preproctrials01.mat', squeeze_me=False)
ap_ch = [str(x[0]) for x in ap_m['data'][0,0]['label'].squeeze()]
print(f'APAVA channels ({len(ap_ch)}): {ap_ch}')


sample_set = sorted(glob.glob(f'{RAW}/sub-001/eeg/*_eeg.set'))[0]
sample_raw = mne.io.read_raw_eeglab(sample_set, preload=False, verbose=False)
adftd_ch = list(sample_raw.ch_names)
print(f'\nADFTD channels ({len(adftd_ch)}): {adftd_ch}')

intersection = [c for c in ap_ch if c in adftd_ch]
missing = [c for c in ap_ch if c not in adftd_ch]
print(f'\nIntersection ({len(intersection)}): {intersection}')
print(f'Missing in ADFTD ({len(missing)}): {missing}')

if len(intersection) < len(ap_ch):
    print(f'\n[WARN] ADFTD покрывает только {len(intersection)}/{len(ap_ch)} каналов APAVA.')
    print(f'       Отсутствующие каналы будут заполнены нулями при сохранении.')


df = pd.read_csv(f'{RAW}/participants.tsv', sep='\t')
print(f'\nADFTD subjects: {len(df)}, groups: {df["Group"].value_counts().to_dict()}')

labels = []
n_total_windows = 0
for _, row in df.iterrows():
    sid = row['participant_id']
    group = row['Group']
    if group == 'F':
        continue
    label = 1 if group == 'A' else 0

    set_files = glob.glob(f'{RAW}/{sid}/eeg/*_eeg.set')
    if not set_files:
        print(f'SKIP {sid}: no .set'); continue

    try:
        raw = mne.io.read_raw_eeglab(set_files[0], preload=True, verbose=False)
    except Exception as e:
        print(f'SKIP {sid}: {e}'); continue

    if abs(raw.info['sfreq'] - FS_TARGET) > 0.1:
        raw.resample(FS_TARGET, verbose=False)
    raw.filter(L_FREQ, H_FREQ, verbose=False)


    data_list = []
    for ch in ap_ch:
        if ch in raw.ch_names:
            data_list.append(raw.get_data(picks=[ch])[0])
        else:
            n_samples = raw.n_times
            data_list.append(np.zeros(n_samples, dtype=np.float32))
    data = np.stack(data_list, axis=0)

    n_samples = data.shape[1]
    windows = []
    for start in range(0, n_samples - WIN + 1, STRIDE):
        windows.append(data[:, start:start+WIN].T)
    if not windows:
        print(f'SKIP {sid}: too short ({n_samples} samples)'); continue

    X = np.stack(windows, axis=0).astype(np.float32)
    np.save(f'{OUT}/Feature/{sid}_data.npy', X)
    subj_num = int(re.search(r'\d+', sid).group())
    labels.append([label, subj_num])
    n_total_windows += X.shape[0]
    print(f'{sid}: X={X.shape}, label={label}')

np.save(f'{OUT}/Label/label.npy', np.array(labels, dtype=np.int64))
print(f'\nSaved {len(labels)} subjects (AD: {sum(l[0]==1 for l in labels)}, HC: {sum(l[0]==0 for l in labels)})')
print(f'Total windows: {n_total_windows}')
