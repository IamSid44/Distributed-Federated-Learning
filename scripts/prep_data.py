"""Download and cache datasets once, before any grid starts (so runs never race on a download).

    python scripts/prep_data.py [name ...]     # default: cifar10 femnist (MNIST downloads on first use)
"""

import sys

from dfl.data.datasets import load_dataset

for name in sys.argv[1:] or ("cifar10", "femnist"):
    print(name, len(load_dataset(name).y_train), "train samples", flush=True)
