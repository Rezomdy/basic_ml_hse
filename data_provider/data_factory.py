from torch.utils.data import DataLoader

from data_provider.metrla_loader import Dataset_METRLA


data_dict = {
    'METRLA': Dataset_METRLA,
}


def data_provider(args, flag):
    if args.data not in data_dict:
        raise KeyError(
            f"Unknown dataset '{args.data}'. "
            f"Registered: {list(data_dict.keys())}. "
            f"Чтобы добавить другие датасеты, откройте data_provider/data_factory.py."
        )
    Data = data_dict[args.data]

    timeenc = 0 if args.embed != 'timeF' else 1

    if flag in ('test', 'val'):
        shuffle_flag, drop_last = False, True
    else:
        shuffle_flag, drop_last = True, True

    data_set = Data(
        args=args,
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=args.freq,
        scale=True,
    )

    data_loader = DataLoader(
        data_set,
        batch_size=args.batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last,
    )

    return data_set, data_loader
