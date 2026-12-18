"""One entry point for inference and evaluation: `cloudweaver <command> [args]` (`--help` per command).

    oracle     (O): curtains generated on the real overpass       evaluate/evaluate_fdl_fm.py
    weave      (3D): curtains woven into a volume + fill          evaluate/weave.py
    ensemble   single-seed weave runs -> one multi-member cache   evaluate/ensemble_seeds.py
    score      per-scene scores, then the tables; `score pkid`:   evaluate/score.py
               the renders' p-KID                                 render/pkid.py
    full-disk  a whole SEVIRI disk, tiled                         evaluate/fm_full_disk.py
    volumes    filled 3D IWC volumes of a weave run               evaluate/fm_3d_fill_volumes.py
    render     6.2 um RTTOV renders of the volumes                render/batch.py
"""
import importlib
import sys

COMMANDS = {
    "oracle": "cloudweaver.evaluate.evaluate_fdl_fm",
    "weave": "cloudweaver.evaluate.weave",
    "sweep3d": "cloudweaver.evaluate.weave",            # the old name, kept working
    "ensemble": "cloudweaver.evaluate.ensemble_seeds",
    "stack": "cloudweaver.evaluate.ensemble_seeds",      # the old name, kept working
    "score": "cloudweaver.evaluate.score",
    "full-disk": "cloudweaver.evaluate.fm_full_disk",
    "volumes": "cloudweaver.evaluate.fm_3d_fill_volumes",
    "render": "cloudweaver.render.batch",
    "pkid": "cloudweaver.render.pkid",                 # = `score pkid`, kept working
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        print(__doc__)
        sys.exit(0 if argv and argv[0] in ("-h", "--help") else 2)
    cmd, rest = argv[0], argv[1:]
    sys.argv = [f"cloudweaver {cmd}", *rest]
    importlib.import_module(COMMANDS[cmd]).main()        # imported here: the heavy ones load torch, rttov


if __name__ == "__main__":
    main()
