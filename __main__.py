"""
Repo entrypoint.

Runs the raytracing demo and produces a 1bpp bitmap (bytes) after initializing
the OpenTX bit renderer.
"""

from __future__ import annotations

import argparse
import os
import site
from pathlib import Path

_AUTOLOAD_MODULE = "open_tx_autoload"
_AUTOLOAD_PTH = "open_tx_autoload.pth"


def _user_site_dir() -> Path:
    return Path(site.getusersitepackages())


def _install_autoload() -> None:
    user_site = _user_site_dir()
    user_site.mkdir(parents=True, exist_ok=True)

    (user_site / f"{_AUTOLOAD_MODULE}.py").write_text(
        """\
\"\"\"OpenTX autoload hook (installed by open-tx `__main__.py --all`).

Applies lightweight defaults for Python GUI apps and initializes `bitrender`
without running the demo scene.
\"\"\"

from __future__ import annotations

import builtins
import os
import sys


os.environ.setdefault("OPEN_TX_ALL", "1")


def _enable_matplotlib_defaults() -> None:
    try:
        import matplotlib as mpl

        mpl.rcParams[\"image.interpolation\"] = \"lanczos\"
        mpl.rcParams[\"image.resample\"] = True
        mpl.rcParams[\"figure.dpi\"] = 120
    except Exception:
        return


def _enable_bitrender_marker() -> None:
    try:
        import bitrender

        bitrender.render()
    except Exception:
        return


def _enable_raytracing_defaults() -> None:
    try:
        import raytracing

        if getattr(raytracing.run_tx, \"__open_tx_wrapped__\", False):
            return

        _orig = raytracing.run_tx

        def _wrapped_run_tx(*args, **kwargs):
            # Only auto-enable live loop when the caller is showing a GUI window.
            show = kwargs.get(\"show\", True)
            if show and \"live\" not in kwargs:
                kwargs[\"live\"] = True
            kwargs.setdefault(\"fps_ai\", True)
            kwargs.setdefault(\"target_fps\", 60.0)
            kwargs.setdefault(\"auto_smooth\", True)
            kwargs.setdefault(\"smooth_alpha\", 0.2)
            # Hard-lock display FPS: if rendering can't keep up, frames repeat
            # but the GUI update cadence stays fixed.
            kwargs.setdefault(\"lock_fps\", True)
            kwargs.setdefault(\"locked_fps\", 60.0)
            return _orig(*args, **kwargs)

        _wrapped_run_tx.__open_tx_wrapped__ = True  # type: ignore[attr-defined]
        raytracing.run_tx = _wrapped_run_tx  # type: ignore[assignment]
    except Exception:
        return


_orig_import = builtins.__import__


def _patched_import(name, globals=None, locals=None, fromlist=(), level=0):
    mod = _orig_import(name, globals, locals, fromlist, level)
    root = name.split(\".\", 1)[0]
    if root == \"matplotlib\":
        _enable_matplotlib_defaults()
    elif root == \"bitrender\":
        _enable_bitrender_marker()
    elif root == \"raytracing\":
        _enable_raytracing_defaults()
    return mod


if builtins.__import__ is not _patched_import:
    builtins.__import__ = _patched_import

# If these are already importable at this point, apply immediately.
if \"matplotlib\" in sys.modules:
    _enable_matplotlib_defaults()
if \"bitrender\" in sys.modules:
    _enable_bitrender_marker()
if \"raytracing\" in sys.modules:
    _enable_raytracing_defaults()
""",
        encoding="utf-8",
    )

    (user_site / _AUTOLOAD_PTH).write_text(
        f"import {_AUTOLOAD_MODULE}\n", encoding="utf-8"
    )


def _uninstall_autoload() -> None:
    user_site = _user_site_dir()
    (user_site / _AUTOLOAD_PTH).unlink(missing_ok=True)
    (user_site / f"{_AUTOLOAD_MODULE}.py").unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(prog="open-tx", add_help=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--all",
        action="store_true",
        help="enable OpenTX hooks for all Python apps (no demo scene)",
    )
    parser.add_argument(
        "--all-off",
        action="store_true",
        help="disable hooks enabled by --all",
    )
    parser.add_argument(
        "--no-show", action="store_true", help="disable matplotlib preview window"
    )
    parser.add_argument(
        "--no-bits", action="store_true", help="disable 1bpp bit output"
    )
    parser.add_argument(
        "--out-bits", type=str, default="", help="write 1bpp bitmap bytes to a file"
    )
    parser.add_argument("--live", action="store_true", help="live preview loop")
    parser.add_argument(
        "--fps-ai", action="store_true", help="adaptive resolution to hit target FPS"
    )
    parser.add_argument("--target-fps", type=float, default=30.0)
    parser.add_argument("--min-scale", type=float, default=0.25)
    parser.add_argument("--max-scale", type=float, default=1.0)
    parser.add_argument(
        "--smooth", action="store_true", help="temporal smoothing in live mode"
    )
    parser.add_argument("--smooth-alpha", type=float, default=0.25)
    parser.add_argument("--ai-scale", type=float, default=1.0)
    parser.add_argument("--ai-strength", type=float, default=0.0)
    args = parser.parse_args()

    if args.all_off:
        _uninstall_autoload()
        return 0

    if args.all:
        # Enable mode for other Python apps. Do not run the demo scene.
        _install_autoload()
        return 0

    if args.no_show:
        os.environ.setdefault("MPLBACKEND", "Agg")

    import opendrivers
    import raytracing

    out_bits = args.out_bits

    opendrivers.init_opentx1()

    bits = raytracing.run_tx(
        width=args.width,
        height=args.height,
        samples=args.samples,
        max_depth=args.max_depth,
        seed=args.seed,
        show=not args.no_show,
        render_bits=not args.no_bits,
        live=bool(args.live),
        fps_ai=bool(args.fps_ai),
        target_fps=float(args.target_fps),
        min_scale=float(args.min_scale),
        max_scale=float(args.max_scale),
        auto_smooth=bool(args.smooth),
        smooth_alpha=float(args.smooth_alpha),
        ai_scale=float(args.ai_scale),
        ai_strength=float(args.ai_strength),
    )

    if out_bits:
        opendrivers.write_bits(out_bits, bits, touch_reload=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
