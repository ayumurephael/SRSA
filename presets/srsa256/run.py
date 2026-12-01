"""Launch or inspect the published single-node, six-GPU SRSA-256 recipe."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--print-plan", action="store_true")
    modes.add_argument("--resume", action="store_true")
    mode = parser.parse_args()
    recipe = json.loads(Path(__file__).with_name("recipe.json").read_text(encoding="utf-8"))
    train = ["-m", "shifted_attention.train"]
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    if mode.print_plan:
        return subprocess.run([sys.executable, *train, "--print-plan", *recipe["arguments"]],
                              env=dict(environment, WORLD_SIZE="6")).returncode
    if not environment.get("CORPUS") or not environment.get("OUTPUT"):
        parser.error("set CORPUS to the pretraining release and OUTPUT to the checkpoint directory")
    output = Path(environment["OUTPUT"])
    output.mkdir(parents=True, exist_ok=True)
    # Match the production launcher's exclusive single-node output lock.
    command = ["flock", "-n", str(output / ".training.lock"), sys.executable,
               "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=6",
               *train, "--dataset", environment["CORPUS"], "--output", str(output),
               *recipe["arguments"]]
    if mode.resume:
        command.append("--resume")
    os.execvpe(command[0], command, environment)


if __name__ == "__main__":
    sys.exit(main())
