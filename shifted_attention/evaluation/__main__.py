import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate dual-stream SRSA checkpoints on released real series")
    cmds = parser.add_subparsers(dest="action", required=True)
    prep = cmds.add_parser("prepare", help="Download and verify public benchmark assets")
    prep.add_argument("--data", required=True, type=Path)
    prep.add_argument("--assets", nargs="+", choices=["tsad","metrics","chamber","msds","msds-services","author"],
                      default=["tsad","chamber","msds"])
    detect = cmds.add_parser("detect", help="Score one observation matrix with frozen six-scale SRSA")
    detect.add_argument("--input", required=True, type=Path, help="NumPy .npy observations, shape [time, channel]")
    detect.add_argument("--output", required=True, type=Path, help="Destination .npy file for point scores")
    detect.add_argument("--checkpoint", type=Path, help="Local copy of the public 16k inference weights")
    detect.add_argument("--device", help="cpu, cuda, or cuda:<index>; default selects a CUDA device if available")
    for name in ("timercd","tsb","rca"):
        cmd = cmds.add_parser(name)
        cmd.add_argument("--checkpoint", type=Path, help="SRSA training checkpoint with model_config and model weights")
        cmd.add_argument("--predictor",choices=["srsa","shifted","severity"] if name=="rca" else ["srsa","shifted","severity","author"],
                         default="srsa")
        cmd.add_argument("--data", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--device", default="cuda")
        if name == "rca":
            cmd.add_argument("--ledger", type=Path, required=True)
            cmd.add_argument("--threshold", type=float, help="Locked source calibration threshold for alarm-conditioned evaluation")
        else:
            cmd.add_argument("--width", type=int)
            cmd.add_argument("--stride", type=int, default=None)
            cmd.add_argument("--author-query-rows",type=int,default=128,
                             help="Maximum exact query rows per tile on large multivariate original-model inputs")
            cmd.add_argument("--split", choices=["U","M","both"], default="both")
            if name == "tsb":
                cmd.add_argument("--readout", choices=["six-scale-softplus", "single-scale"],
                                 help="SRSA defaults to six-scale-softplus; single-scale reproduces prefix scoring")
            if name == "timercd":
                cmd.add_argument("--metric-engine",choices=["fast","default"],default="fast",
                                 help="Published integration implements both threshold grids; fast is its CLI default")
    industrial = cmds.add_parser("industrial", help="Ingest a release-specific SWaT/WADI or MSDS entity spec")
    industrial.add_argument("--spec", type=Path, required=True)
    industrial.add_argument("--data", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "tsb" and args.readout == "six-scale-softplus" and args.predictor != "srsa":
        parser.error("--readout six-scale-softplus requires --predictor srsa")
    use_release = args.action == "tsb" and args.predictor == "srsa" and args.readout != "single-scale"
    if getattr(args,"predictor",None) in {"srsa","shifted"} and args.checkpoint is None and not use_release:
        parser.error("the SRSA predictor requires --checkpoint")
    if args.action == "prepare":
        from .assets import prepare
        prepare(args.data, args.assets)
    elif args.action == "industrial":
        from .adapters import industrial_import
        industrial_import(args.spec, args.data)
    elif args.action == "detect":
        import numpy as np
        from .softplus import SixScaleSoftplus
        if args.input.resolve() == args.output.resolve() or args.output.suffix.lower() != ".npy":
            parser.error("Choose a distinct .npy file for --output")
        observations = np.load(args.input, allow_pickle=False)
        detector = SixScaleSoftplus.from_pretrained(args.checkpoint, device=args.device)
        scores = detector.decision_function(observations)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("wb") as stream:
            np.save(stream, scores, allow_pickle=False)
    elif args.action == "rca":
        from .rca import run
        run(args)
    else:
        from .tsad import run
        run(args)


if __name__ == "__main__":
    main()
