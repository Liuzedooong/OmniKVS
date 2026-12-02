"""Explicit experimental server entry point; fail closed on partial install."""
import os
if os.environ.get('REV15_MODE'):
    try:
        from rev15_install import install
        install()
    except BaseException as exc:
        # CPython logs and ignores normal sitecustomize exceptions. A partial
        # experiment install must instead stop the worker before any request.
        raise SystemExit('Rev15 installation failed: ' + repr(exc)) from exc
