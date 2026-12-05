"""Standalone resumable download worker; exits if the API parent dies.

    python -m local_llm.download_worker <repo> <hf_hub> [spec.json]

spec.json (optional): {"allow_patterns": [...], "revision": "<commit>"} —
image checkpoints fetch only the files their runtime reads, at the commit it
pins."""
import json
import os
import sys
import threading
import time
from pathlib import Path

from . import hf


def main():
    parent = os.getppid()
    spec = {}
    if len(sys.argv) > 3:
        spec = json.loads(Path(sys.argv[3]).read_text() or "{}")

    def watch_parent():
        while os.getppid() == parent:
            time.sleep(1)
        os._exit(1)

    threading.Thread(target=watch_parent, daemon=True).start()
    hf.download(sys.argv[1], hf_hub=Path(sys.argv[2]),
                allow_patterns=spec.get("allow_patterns"),
                revision=spec.get("revision"))


if __name__ == "__main__":
    main()
