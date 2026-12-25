"""What one client does: train the model it receives on its own photos."""

import json
from pathlib import Path

import numpy as np
import torch
from flwr.app import ArrayRecord, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from src.data import Split
from src.models import SmallCNN
from src.train_central import set_seed, train_epoch


def local_train(model, split, lr, client, round_number, seed, mu=0.0, epochs=1, batch_size=64):
    """Train `model` in place on one client's photos. Returns the last epoch's mean loss.

    The learning rate is the same in every round. If it decayed to nearly zero, as in the
    centralised run, the last round would barely move the clients away from the global
    model, and their explanations would agree for that reason alone.
    """
    # Every client and round gets its own batch order, and all of them are repeatable.
    stream = np.random.SeedSequence([seed, client, round_number]).generate_state(1)[0]
    rng = torch.Generator().manual_seed(int(stream))
    anchor = [p.detach().clone() for p in model.parameters()]  # the model as received
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    for _ in range(epochs):
        loss = train_epoch(model, split, optimizer, batch_size, rng, mu, anchor)
    return loss


def client_split(image_dir, partition_file, client):
    """Load only this client's photos from the prepared arrays."""
    idx = np.array(json.loads(Path(partition_file).read_text())[client])
    images = np.load(Path(image_dir) / "train_images.npy", mmap_mode="r")[idx]
    labels = np.load(Path(image_dir) / "train_labels.npy")[idx]
    return Split(torch.from_numpy(images), torch.from_numpy(labels), idx.tolist())


app = ClientApp()


@app.train()
def train(message, context):
    """Flower calls this once per client in every round."""
    config = message.content["config"]
    client = int(context.node_config["partition-id"])
    set_seed(config["seed"])

    model = SmallCNN()
    model.load_state_dict(message.content["arrays"].to_torch_state_dict())
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    split = client_split(config["image-dir"], config["partition-file"], client)
    loss = local_train(
        model, split, client=client, seed=config["seed"], round_number=config["server-round"],
        lr=config["lr"], mu=config.get("proximal-mu", 0.0), epochs=config["local-epochs"])

    # Only weights and three numbers go back to the server. The photos never leave.
    weights = {name: value.cpu() for name, value in model.state_dict().items()}
    reply = RecordDict({
        "arrays": ArrayRecord(weights),
        "metrics": MetricRecord({"num-examples": len(split), "train-loss": loss, "client": client}),
    })
    return Message(content=reply, reply_to=message)
