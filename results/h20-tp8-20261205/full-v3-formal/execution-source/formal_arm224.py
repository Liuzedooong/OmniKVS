"""Run one frozen224 comparison arm using the unchanged service lifecycle."""
from pathlib import Path
import json
import shutil
import signal
import subprocess
import sys


def run(argv):
    process = subprocess.Popen(argv)
    try:
        code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, argv)
    except BaseException:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            process.wait()
        raise


def main():
    config = json.loads(Path(sys.argv[1]).read_text())
    argv = config['replay_argv']
    out = Path(argv[argv.index('--out') + 1])
    context = out / 'preflight/preflight.json'
    if not context.exists():
        assert config['arm'] == 'full', 'The fixed sequence captures actual224 context at Full'
        capture = list(argv)
        capture[capture.index('replay')] = 'capture-context'
        offset = capture.index('--preflight')
        del capture[offset:offset + 2]
        run(capture)
        shutil.copyfile(context, out / 'ACTUAL_HOST_CONTEXT.json')
    run(argv)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('owned stage terminated')))
    main()
