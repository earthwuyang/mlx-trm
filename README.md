# MLX Tiny Recursive Models

Simplified reimplementation of [TinyRecursiveModels](https://github.com/SamsungSAILMontreal/TinyRecursiveModels) using [MLX](https://github.com/ml-explore/mlx).

## Usage

1. Setup the environment

   ```bash
   uv sync
   source .venv/bin/activate
   ```
2. Adjust model config in `train.py`

   ```python
   @dataclass
   class ModelConfig:
       in_channels: int
       depth: int
       dim: int
       heads: int
       patch_size: tuple
       n_outputs: int
       pool: str = "cls" # mean or cls
       n: int = 6  # latent steps
       T: int = 3  # deep steps
       halt_max_steps: int = 8  # maximum supervision steps
       halt_exploration_prob: float = 0.2  # exploratory q probability
       halt_follow_q: bool = True  # follow q (True) or max steps (False)
       moe_enabled: bool = False
       moe_num_experts: int = 4
       moe_aux_weight: float = 0.01
       pondernet_enabled: bool = False
       pondernet_alpha: float = 0.5
       pondernet_beta: float = 0.01
   ```
3. Train on MNIST, CIFAR-10, or Sudoku Extreme (see `python train.py --help`):
   ```bash
   python train.py --dataset mnist
   python train.py --dataset cifar10
   python train.py --dataset sudoku_extreme --data_dir ./data/sudoku_extreme_1k_aug_1k
   ```
4. Optional toggles (CLI):
   ```bash
   python train.py --moe --moe_experts 4
   python train.py --pondernet --ponder_alpha 0.5 --ponder_beta 0.01
   ```

## Notes

- Hyperparams are currently hardcoded for faster experimentation.
- Only MNIST and CIFAR-10 are supported at the moment.
- `uv` handles virtual environment creation automatically.
- PonderNet halting trains with a fixed `halt_max_steps` loop; there is no early stopping during evaluation.
