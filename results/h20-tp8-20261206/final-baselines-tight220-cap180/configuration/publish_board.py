"""Queue factual updates for the existing sole board coordinator; never Git."""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    entry=Path(sys.argv[1]).resolve()
    delegation=json.loads((HERE/'BOARD_PUBLICATION_DELEGATION.json').read_text())
    assert delegation['active'] is True
    outbox=Path(delegation['outbox']);outbox.mkdir(exist_ok=True)
    name='FINAL_BASELINES_CAP180_'+entry.name;raw=entry.read_bytes()
    (outbox/name).write_bytes(raw)
    (outbox/(Path(name).stem+'.json')).write_text(json.dumps(dict(
        coordinator=delegation['coordinator'],source=str(entry),sha256=sha256(raw).hexdigest(),
        pending_board_upload=True),indent=2)+'\n')
    print('Queued for sole board coordinator:',name)
