"""Terminal progress and status messages for long-running data checks."""

import sys

from tqdm import tqdm


def status(message, level="info"):
    colors = {"info": "36", "success": "32", "error": "31"}
    if sys.stderr.isatty():
        message = f"\033[{colors[level]}m{message}\033[0m"
    tqdm.write(message, file=sys.stderr)


def progress(files, root, description):
    status(f"{description}: checking {len(files)} files in {root}")
    with tqdm(total=len(files), desc=description, unit="file",
              colour="cyan" if sys.stderr.isatty() else None,
              mininterval=1, file=sys.stderr) as bar:
        for path in files:
            bar.set_postfix_str(str(path.relative_to(root)), refresh=True)
            yield path
            bar.update()