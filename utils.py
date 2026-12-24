# @author: Hokyee Jau
# @date: 2025/11/16

import os
import logging
from pathlib import Path


def get_n_params(model):
    pp=0
    for p in list(model.parameters()):
        nn=1
        for s in list(p.size()):
            nn = nn*s
        pp += nn
    return pp


def ensure_dir(dirname):
    if not Path(dirname).is_dir():
        os.makedirs(dirname)


def get_logger(verbosity=1, input_file=None, name="torchlog") -> logging.Logger:
    """ Logger for logging information

    :param verbosity: record type
    :param input_file: file name
    """
    level_dict = {0: logging.DEBUG,
                  1: logging.INFO,
                  2: logging.WARNING}
    formatter = logging.Formatter("%(message)s")

    logger = logging.getLogger(name)
    logger.setLevel(level_dict[verbosity])

    log_dir = os.path.dirname(input_file)
    ensure_dir(log_dir)

    fh = logging.FileHandler(input_file, mode='w')
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger