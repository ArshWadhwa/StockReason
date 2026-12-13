from .evaluate import evaluate
from ..common.cli import module_cli


if __name__ == "__main__":
    module_cli(evaluate, "factor_r2_regime")
