# Development and training environments

RIPOT requires Python 3.12. Use `uv sync --locked --python 3.12 --extra eval` for
development and CPU evaluation. Git is required for development. GitHub CLI is
optional and is used for authentication only when explicitly enabled.

Check available disk space before adding dependencies. The CPU environment
requires neither CUDA libraries nor model weights. Optional training uses a
separate environment with a CUDA-capable GPU, a compatible driver and PyTorch
build, and room for the downloads and checkpoints. [Training guide](TRAINING.md)

On supported Linux systems, `ripot doctor` reports power and hardware information
and whether a credential is configured. Real training requires verified AC
power and both authorization controls documented in the training guide.
