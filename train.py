import argparse

import mlx.core as mx
import mlx.optimizers as optim

from data.vision import cifar10, mnist
from data.sudoku import sudoku_extreme
from models import trm
from training.trainer import Trainer

parser = argparse.ArgumentParser(add_help=True)
parser.add_argument(
    "--dataset",
    type=str,
    default="mnist",
    choices=["mnist", "cifar10", "sudoku_extreme"],
    help="dataset to use",
)
parser.add_argument("-b", "--batch_size", type=int, default=2048, help="batch size")
parser.add_argument("-e", "--epochs", type=int, default=100, help="number of epochs")
parser.add_argument("--lr", type=float, default=3e-4, help="learning rate")
parser.add_argument("--seed", type=int, default=0, help="random seed")
parser.add_argument("--cpu", action="store_true", help="use cpu only")
parser.add_argument(
    "--data_dir",
    type=str,
    default="data/sudoku_extreme_1k_aug_1k",
    help="data directory for sudoku_extreme",
)
parser.add_argument("--moe", action="store_true", help="enable MoE feedforward")
parser.add_argument("--moe_experts", type=int, default=4, help="number of MoE experts")
parser.add_argument(
    "--pondernet", action="store_true", help="enable PonderNet halting"
)
parser.add_argument(
    "--ponder_alpha", type=float, default=0.5, help="PonderNet geometric prior alpha"
)
parser.add_argument(
    "--ponder_beta", type=float, default=0.01, help="PonderNet KL weight"
)


def main(args):
    if args.cpu:
        mx.set_default_device(mx.cpu)
    mx.random.seed(args.seed)

    if args.dataset == "mnist":
        train_data, test_data, meta = mnist(args.batch_size)
    elif args.dataset == "cifar10":
        train_data, test_data, meta = cifar10(args.batch_size)
    elif args.dataset == "sudoku_extreme":
        train_data, test_data, meta = sudoku_extreme(args.batch_size, args.data_dir)
    else:
        raise NotImplementedError(f"{args.dataset=} is not implemented.")
    n_inputs = next(train_data)["image"].shape[1:]
    train_data.reset()

    if args.dataset == "sudoku_extreme":
        config = trm.ModelConfig(
            in_channels=1,
            depth=2,
            dim=64,
            heads=4,
            patch_size=(1, 1),
            n_outputs=9,
            pool="none",
            moe_enabled=args.moe,
            moe_num_experts=args.moe_experts,
            pondernet_enabled=args.pondernet,
            pondernet_alpha=args.ponder_alpha,
            pondernet_beta=args.ponder_beta,
        )
    else:
        config = trm.ModelConfig(
            in_channels=n_inputs[-1],
            depth=2,
            dim=64,
            heads=4,
            patch_size=(4, 4),
            n_outputs=10,
            moe_enabled=args.moe,
            moe_num_experts=args.moe_experts,
            pondernet_enabled=args.pondernet,
            pondernet_alpha=args.ponder_alpha,
            pondernet_beta=args.ponder_beta,
        )
    model = trm.Model(config)
    model.summary()

    n_steps = args.epochs * meta["steps_per_epoch"]
    n_linear = n_steps * 0.10
    linear = optim.linear_schedule(0, args.lr, steps=n_linear)
    cosine = optim.cosine_decay(args.lr, n_steps - n_linear, 0)
    lr_schedule = optim.join_schedules([linear, cosine], [n_linear])
    optimizer = optim.AdamW(
        learning_rate=lr_schedule, betas=(0.9, 0.999), weight_decay=0.01
    )

    manager = Trainer(model, optimizer)
    manager.train(
        train_data,
        val=test_data,
        epochs=args.epochs,
        meta=meta,
        early_stopping_metric="val_acc",
        early_stopping_patience=3,
        checkpoint_dir="./checkpoints",
    )

    #! plotting
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3))
    lw = 2
    ax.plot(mx.array(manager.train_acc_trace) * 100, label="train", color="r", lw=lw)
    ax.plot(mx.array(manager.val_acc_trace) * 100, label="val", color="b", lw=lw)
    ax.legend()
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    fig.tight_layout()
    fig.savefig("training_curves.png")

    if args.dataset == "sudoku_extreme":
        model.eval()
        test_data.reset()
        batch = next(test_data)
        batch = {k: mx.array(v) for k, v in batch.items()}
        carry = model.initial_carry(batch)
        for _ in range(model.config.halt_max_steps):
            carry, outputs = model(carry, batch)
        preds = mx.argmax(outputs["logits"], axis=-1)[0].reshape(
            meta["grid_size"], meta["grid_size"]
        )
        target = batch["label"][0].reshape(meta["grid_size"], meta["grid_size"])
        print("Sudoku prediction:")
        print(preds + 1)
        print("Sudoku target:")
        print(target + 1)


if __name__ == "__main__":
    main(parser.parse_args())
