from contextlib import contextmanager
from functools import partial
import os

import mlx.core as mx
import mlx.nn as nn
from mlx.optimizers import Optimizer, clip_grad_norm
from mlx.utils import tree_map, tree_flatten
from tqdm import tqdm


def ema_update(ema_params, model, alpha=0.95):
    return tree_map(
        lambda a, b: a * alpha + (1 - alpha) * b, ema_params, model.parameters()
    )


@contextmanager
def use_ema(model, ema_params):
    orig = model.parameters()
    model.update(ema_params)
    try:
        yield
    finally:
        model.update(orig)


class Trainer:
    def __init__(self, model: nn.Module, optimizer: Optimizer):
        self.model = model
        self.optimizer = optimizer

        self.ema_params = model.parameters()

        self.train_error_trace: list[float] = []
        self.train_acc_trace: list[float] = []
        self.val_error_trace: list[float] = []
        self.val_acc_trace: list[float] = []

    def eval_fn(self, carry, batch):
        carry, outputs = self.model(carry, batch)
        label = carry["current_data"]["label"]
        pred = outputs["logits"]
        ce, is_correct = self._ce_per_sample(pred, label)

        moe_aux_loss = outputs.get("moe_aux_loss", mx.array(0.0))
        if self.model.config.pondernet_enabled:
            q_t = outputs["ponder_q"]
            ponder_alpha = self.model.config.pondernet_alpha
            max_steps = self.model.config.halt_max_steps
            t = carry["steps"].astype(mx.float32)
            p_t = mx.where(
                t >= max_steps,
                mx.power(ponder_alpha, max_steps - 1),
                (1 - ponder_alpha) * mx.power(ponder_alpha, t - 1),
            )
            eps = 1e-8
            ponder_kl = q_t * (mx.log(q_t + eps) - mx.log(p_t + eps))
            loss = mx.mean(q_t * ce) + self.model.config.pondernet_beta * mx.mean(
                ponder_kl
            )
        else:
            bce = nn.losses.binary_cross_entropy(
                outputs["q_halt_logits"], is_correct, with_logits=True, reduction="mean"
            )
            loss = mx.mean(ce) + 0.5 * bce
        loss = loss + self.model.config.moe_aux_weight * moe_aux_loss

        stats = {
            "q_prob_mean": mx.sigmoid(outputs["q_halt_logits"]).mean(),
            "frac_halted": carry["halted"].mean(),  # fraction halted
            "avg_steps": carry["steps"].mean(),  # average step index
        }

        return loss, carry, mx.sum(is_correct), stats

    def _ce_per_sample(self, pred, label):
        if label.ndim > 1:
            pred_labels = mx.argmax(pred, axis=-1)
            is_correct = mx.all(pred_labels == label, axis=1)
            pred_flat = pred.reshape(-1, pred.shape[-1])
            label_flat = label.reshape(-1)
            ce = nn.losses.cross_entropy(pred_flat, label_flat, reduction="none")
            ce = ce.reshape(label.shape[0], -1).mean(axis=1)
        else:
            pred_labels = mx.argmax(pred, axis=1)
            is_correct = pred_labels == label
            ce = nn.losses.cross_entropy(pred, label, reduction="none")
        return ce, is_correct

    def train(
        self,
        train,
        val=None,
        epochs: int = 10,
        meta=None,
        early_stopping_metric: str = "val_acc",
        early_stopping_patience: int = 3,
        checkpoint_dir: str = "./checkpoints",
    ):
        state = [self.model.state, self.optimizer.state]
        best_metric = None
        epochs_since_improve = 0
        if val is not None:
            os.makedirs(checkpoint_dir, exist_ok=True)

        @partial(mx.compile, inputs=state, outputs=state)
        def step(carry, batch):
            train_step_fn = nn.value_and_grad(self.model, self.eval_fn)
            (loss, carry, correct, stats), grads = train_step_fn(carry, batch)
            grads, _ = clip_grad_norm(grads, max_norm=1.0)
            self.optimizer.update(self.model, grads)
            return loss, carry, correct, stats

        @partial(mx.compile, inputs=state, outputs=state)
        def pondernet_step(batch):
            def unroll_eval(_carry, _batch):
                carry = self.model.initial_carry(_batch)
                max_steps = self.model.config.halt_max_steps
                label = _batch["label"]
                expected_loss = mx.zeros((label.shape[0],), dtype=mx.float32)
                ponder_kl = mx.zeros((label.shape[0],), dtype=mx.float32)
                moe_aux_total = mx.array(0.0)
                last_is_correct = mx.zeros((label.shape[0],), dtype=mx.bool_)
                last_outputs = None

                for _ in range(max_steps):
                    carry, outputs = self.model(carry, _batch)
                    last_outputs = outputs
                    ce, is_correct = self._ce_per_sample(outputs["logits"], label)
                    last_is_correct = is_correct

                    q_t = outputs["ponder_q"]
                    ponder_alpha = self.model.config.pondernet_alpha
                    t = carry["steps"].astype(mx.float32)
                    p_t = mx.where(
                        t >= max_steps,
                        mx.power(ponder_alpha, max_steps - 1),
                        (1 - ponder_alpha) * mx.power(ponder_alpha, t - 1),
                    )
                    eps = 1e-8
                    ponder_kl = ponder_kl + q_t * (
                        mx.log(q_t + eps) - mx.log(p_t + eps)
                    )
                    expected_loss = expected_loss + q_t * ce
                    moe_aux_total = moe_aux_total + outputs.get(
                        "moe_aux_loss", mx.array(0.0)
                    )

                loss = mx.mean(expected_loss) + self.model.config.pondernet_beta * mx.mean(
                    ponder_kl
                )
                loss = loss + self.model.config.moe_aux_weight * moe_aux_total

                stats = {
                    "q_prob_mean": mx.sigmoid(last_outputs["q_halt_logits"]).mean(),
                    "frac_halted": carry["halted"].mean(),
                    "avg_steps": carry["steps"].mean(),
                }
                return loss, carry, mx.sum(last_is_correct), stats

            train_step_fn = nn.value_and_grad(self.model, unroll_eval)
            (loss, _carry, correct, stats), grads = train_step_fn(None, batch)
            grads, _ = clip_grad_norm(grads, max_norm=1.0)
            self.optimizer.update(self.model, grads)
            return loss, correct, stats

        carry = None

        # epoch_bar = tqdm(range(epochs), desc="Training", unit="epoch")
        # for _ in epoch_bar:
        for epoch in range(epochs):
            print(f"Epoch: {epoch}")
            self.model.train()
            train.reset()
            total_loss, total_correct, n = 0, 0, 0

            q_prob_accum = 0.0
            frac_halted_accum = 0.0
            avg_steps_accum = 0.0
            n_batches = 0

            batch_bar = tqdm(
                train, total=meta["steps_per_epoch"], desc="Batch", unit="batch"
            )
            for batch in batch_bar:
                batch = {k: mx.array(v) for k, v in batch.items()}
                if self.model.config.pondernet_enabled:
                    loss, correct, stats = pondernet_step(batch)
                else:
                    if (carry is None) or (
                        carry["halted"].shape[0] != batch["image"].shape[0]
                    ):  # reset for different batch sizes
                        carry = self.model.initial_carry(batch)

                    loss, carry, correct, stats = step(carry, batch)
                mx.eval(state)

                self.ema_params = ema_update(self.ema_params, self.model)

                total_loss += loss.item() * batch["image"].shape[0]
                total_correct += int(correct)
                n += batch["image"].shape[0]

                q_prob_accum += float(stats["q_prob_mean"])
                frac_halted_accum += float(stats["frac_halted"])
                avg_steps_accum += float(stats["avg_steps"])
                n_batches += 1
                batch_postfix = {
                    "train_loss": f"{(total_loss / n):.3f}",
                    "train_acc": f"{(total_correct / n):.3f}",
                    "p_halt": f"{q_prob_accum / n_batches:.3f}",
                    "frac_halt": f"{frac_halted_accum / n_batches:.3f}",
                    "avg_steps": f"{avg_steps_accum / n_batches:.2f}",
                }
                batch_bar.set_postfix(batch_postfix)

            avg_train_loss = total_loss / n
            avg_train_acc = total_correct / n

            self.train_error_trace.append(avg_train_loss)
            self.train_acc_trace.append(avg_train_acc)

            postfix = {
                "train_loss": f"{avg_train_loss:.3f}",
                "train_acc": f"{avg_train_acc:.3f}",
                "p_halt": f"{q_prob_accum / n_batches:.3f}",
                "frac_halt": f"{frac_halted_accum / n_batches:.3f}",
                "avg_steps": f"{avg_steps_accum / n_batches:.2f}",
            }

            if val is not None:
                avg_val_loss, avg_val_acc = self.evaluate(val)
                self.val_error_trace.append(avg_val_loss)
                self.val_acc_trace.append(avg_val_acc)
                postfix.update(
                    {"val_loss": f"{avg_val_loss:.3f}", "val_acc": f"{avg_val_acc:.3f}"}
                )
                print(f"val_loss: {avg_val_loss:.3f} val_acc: {avg_val_acc:.3f}")
                current_metric = (
                    avg_val_acc
                    if early_stopping_metric == "val_acc"
                    else avg_val_loss
                )
                is_better = (
                    best_metric is None
                    or (
                        current_metric > best_metric
                        if early_stopping_metric == "val_acc"
                        else current_metric < best_metric
                    )
                )
                if is_better:
                    best_metric = current_metric
                    epochs_since_improve = 0
                    flat_params = dict(tree_flatten(self.model.parameters()))
                    mx.savez(os.path.join(checkpoint_dir, "best_model.npz"), **flat_params)
                else:
                    epochs_since_improve += 1
                    if epochs_since_improve >= early_stopping_patience:
                        print(
                            f"Early stopping at epoch {epoch}: "
                            f"{early_stopping_metric} did not improve for "
                            f"{early_stopping_patience} epochs."
                        )
                        break

            # epoch_bar.set_postfix(postfix)

    def evaluate(self, test):
        self.model.eval()
        test.reset()
        total_loss, total_correct, n = 0, 0, 0

        with use_ema(self.model, self.ema_params):
            for batch in test:
                batch = {k: mx.array(v) for k, v in batch.items()}
                carry = self.model.initial_carry(batch)

                max_steps = self.model.config.halt_max_steps
                if self.model.config.pondernet_enabled:
                    label = batch["label"]
                    expected_loss = mx.zeros((label.shape[0],), dtype=mx.float32)
                    ponder_kl = mx.zeros((label.shape[0],), dtype=mx.float32)
                    last_is_correct = mx.zeros((label.shape[0],), dtype=mx.bool_)
                    last_outputs = None
                    for _ in range(max_steps):
                        carry, outputs = self.model(carry, batch)
                        last_outputs = outputs
                        ce, is_correct = self._ce_per_sample(outputs["logits"], label)
                        last_is_correct = is_correct
                        q_t = outputs["ponder_q"]
                        ponder_alpha = self.model.config.pondernet_alpha
                        t = carry["steps"].astype(mx.float32)
                        p_t = mx.where(
                            t >= max_steps,
                            mx.power(ponder_alpha, max_steps - 1),
                            (1 - ponder_alpha) * mx.power(ponder_alpha, t - 1),
                        )
                        eps = 1e-8
                        ponder_kl = ponder_kl + q_t * (
                            mx.log(q_t + eps) - mx.log(p_t + eps)
                        )
                        expected_loss = expected_loss + q_t * ce
                    loss = mx.mean(expected_loss) + self.model.config.pondernet_beta * mx.mean(
                        ponder_kl
                    )
                    correct = mx.sum(last_is_correct)
                else:
                    for _ in range(max_steps):
                        loss, carry, correct, stats = self.eval_fn(carry, batch)

                total_loss += loss.item() * batch["image"].shape[0]
                total_correct += int(correct)
                n += batch["image"].shape[0]

        avg_loss = total_loss / n
        avg_acc = total_correct / n

        return avg_loss, avg_acc
