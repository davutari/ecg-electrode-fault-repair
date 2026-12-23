"""Download of the selected records of MIMIC-IV-ECG 1.0 from physionet.org (open access, ODbL). Run only after the author's yes to number and size.

Reads selection.csv, fetches <record>.hea and <record>.dat with a few connections, skips files that are complete, checks every signal
with the checksum of its header, and can be stopped and started again at any time.
Usage: mimic_download.py <folder> [--connections 8] [--list]        mimic_download.py test
"""
import argparse
import http.client
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

HOST, BASE = "physionet.org", "/files/mimic-iv-ecg/1.0/"


def complete(base):
    """Header present, signal file of the announced length, 16 bit checksums of all signals correct."""
    hea, dat = Path(f"{base}.hea"), Path(f"{base}.dat")
    if not (hea.exists() and dat.exists()):
        return False
    lines = [q.split() for q in hea.read_text().splitlines() if q and not q.startswith("#")]
    n, length = int(lines[0][1]), int(lines[0][3])
    if dat.stat().st_size != 2 * n * length:
        return False
    x = np.fromfile(dat, "<i2").reshape(length, n).astype(np.int64)
    return all((int(x[:, k].sum()) - int(q[6])) % 65536 == 0 for k, q in enumerate(lines[1:1 + n]))


def fetch(connection, name, target):
    connection.request("GET", BASE + name, headers={"User-Agent": "python-http"})
    r = connection.getresponse()
    body = r.read()
    if r.status != 200:
        raise OSError(f"{r.status} {name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    part.write_bytes(body)
    part.replace(target)
    return len(body)


def run(folder, names, connections, host=HOST, secure=True, attempts=6):
    todo, state, lock = queue.Queue(), dict(bytes=0, done=0, failed=[]), threading.Lock()
    for n in names:
        todo.put((n, 0))
    t0 = time.time()

    def worker():
        c = None
        while True:
            try:
                n, tried = todo.get_nowait()
            except queue.Empty:
                return
            try:
                size = 0
                if not complete(folder / n):
                    c = c or (http.client.HTTPSConnection if secure else http.client.HTTPConnection)(host, timeout=60)
                    size = fetch(c, n + ".hea", folder / (n + ".hea")) + fetch(c, n + ".dat", folder / (n + ".dat"))
                    if not complete(folder / n):
                        raise OSError(f"checksum {n}")
                with lock:
                    state["bytes"] += size
                    state["done"] += 1
                    if state["done"] % 500 == 0:
                        v = state["bytes"] / (time.time() - t0)
                        print(f"{state['done']}/{len(names)} records, {state['bytes'] / 1e6:.0f} MB, {v / 1e3:.0f} kB/s, {time.strftime('%H:%M:%S')}", flush=True)
            except Exception as e:
                if c is not None:
                    c.close()
                c = None
                if tried + 1 < attempts:
                    time.sleep(2 * (tried + 1))
                    todo.put((n, tried + 1))
                else:
                    with lock:
                        state["failed"].append((n, str(e)))

    threads = [threading.Thread(target=worker) for _ in range(connections)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    print(f"finished: {state['done']} of {len(names)} records complete, {state['bytes'] / 1e6:.0f} MB in {(time.time() - t0) / 60:.1f} min; failed {len(state['failed'])} {state['failed'][:5]}")
    return state


def _test():
    """Local server with synthetic records, one of them damaged on the server."""
    import functools
    import http.server
    import wfdb
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        root, out = Path(d) / "server", Path(d) / "client"
        names = [f"files/p1000/p1000000{i}/s4000000{i}/4000000{i}" for i in range(6)]
        for n in names:
            f = root / BASE.strip("/") / n
            f.parent.mkdir(parents=True)
            wfdb.wrsamp(f.name, fs=500, units=["mV"] * 12, sig_name=[f"L{q}" for q in range(12)], p_signal=rng.normal(0, 1, (5000, 12)), fmt=["16"] * 12, write_dir=str(f.parent))
        bad = root / BASE.strip("/") / (names[3] + ".dat")
        b = bytearray(bad.read_bytes())
        b[1000] ^= 1
        bad.write_bytes(b)

        class Quiet(http.server.SimpleHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

        s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(root)))
        threading.Thread(target=s.serve_forever, daemon=True).start()
        r = run(out, names, 3, f"127.0.0.1:{s.server_port}", False, attempts=2)
        assert r["done"] == 5 and [q[0] for q in r["failed"]] == [names[3]] and all(complete(out / n) for n in names if n != names[3])
        assert run(out, [n for n in names if n != names[3]], 2, f"127.0.0.1:{s.server_port}", False)["bytes"] == 0
        s.shutdown()
    print("test passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--connections", type=int, default=8)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.folder == "test":
        _test()
        sys.exit()
    sel = pd.read_csv(Path(a.folder) / "selection.csv", dtype=str)
    wanted = list(pd.unique(pd.concat([sel.record, sel.record_repeat])))
    if a.list:
        print(f"{len(wanted)} records, about {len(wanted) * 120626 / 1e6:.0f} MB; complete on disk {sum(complete(Path(a.folder) / n) for n in wanted)}")
    else:
        run(Path(a.folder), wanted, a.connections)
