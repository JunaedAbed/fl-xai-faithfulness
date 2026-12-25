"""Share the training photos out between the clients."""

import numpy as np


def partition(labels, n_clients=5, alpha=None, seed=0, min_size=50):
    """Return one array of training indices per client. Every photo goes to one client.

    alpha=None is the IID split: shuffle, then cut into equal parts.

    Otherwise, for every class, a Dirichlet(alpha) draw decides what share of its photos
    each client gets. A small alpha gives most of a class to one or two clients; a large
    alpha gives everyone a similar share. The draw is repeated until every client has at
    least `min_size` photos, because a client with almost no data cannot train.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    if alpha is None:
        return [np.sort(part) for part in np.array_split(rng.permutation(len(labels)), n_clients)]

    for _ in range(1000):
        clients = [[] for _ in range(n_clients)]
        for label in np.unique(labels):
            idx = rng.permutation(np.flatnonzero(labels == label))
            shares = rng.dirichlet([alpha] * n_clients)
            cuts = (np.cumsum(shares)[:-1] * len(idx)).astype(int)
            for client, part in zip(clients, np.split(idx, cuts)):
                client.append(part)
        clients = [np.sort(np.concatenate(parts)) for parts in clients]
        if min(map(len, clients)) >= min_size:
            return clients
    raise RuntimeError(f"No split gave every client {min_size} photos; lower min_size.")


def class_counts(labels, clients, n_classes=10):
    """Photos per client (rows) and class (columns)."""
    labels = np.asarray(labels)
    return np.stack([np.bincount(labels[idx], minlength=n_classes) for idx in clients])
