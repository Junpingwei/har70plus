import argparse
import os
from pathlib import Path
import subprocess
import sys


root = Path(__file__).resolve().parent
os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                  PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")


def run(name, folder, *args):
    print("Running", name, flush=True)
    command = [sys.executable,"-u",str(root/"src"/name),str(folder),*args]
    subprocess.run(command,check=True,cwd=root)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("rerun"))
    parser.add_argument("--jobs",type=int,default=4)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--verify",action="store_true")
    options.add_argument("--summarize",action="store_true")
    args = parser.parse_args()
    folder = args.out.resolve()
    if args.verify:
        run("verify.py",folder)
        return
    if not args.summarize:
        if folder.exists():
            parser.error("Choose a new output directory or use --verify with an existing run.")
        run("experiment.py",folder,"--jobs",str(args.jobs))
        run("checkpoint.py",folder)
    run("analysis.py",folder)
    run("sensitivity.py",folder)
    run("verify.py",folder)
    run("plots.py",folder)
    print("Results saved in",folder)


if __name__ == "__main__":
    main()
