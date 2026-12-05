"""Write historical regression artifacts for the configured splits."""

import json

from tradelens import regression
from tradelens.config import load_config


def main() -> None:
    output = regression.run_regression(load_config())
    print(json.dumps(output["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
