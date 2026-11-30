"""Publish a Perfetto-compatible merged kernel-shape trace after all rank exports."""

import gzip
import os
import tempfile
from pathlib import Path

import orjson


def write_events(stream, events, *, first=True):
    for pos in range(0, len(events), 1024):
        if not first or pos:
            stream.write(b",")
        stream.write(orjson.dumps(events[pos : pos + 1024])[1:-1])


def _merge(files, destination):
    # Kineto's process, flow and stack-frame IDs are rank-local. Perfetto
    # expects numeric process IDs and a common time base.
    metadata = {}
    devices = []
    frames = {}
    first = True
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmpdir:
        tmp = Path(tmpdir) / "merged.gz"
        with gzip.open(tmp, "wb", compresslevel=1) as out:
            out.write(b'{"traceEvents":[')
            for rank, path in enumerate(sorted(files)):
                with gzip.open(path, "rb") as src:
                    data = orjson.loads(src.read())
                events = data.pop("traceEvents")
                devices.extend(data.pop("deviceProperties", []))
                local_frames = data.pop("stackFrames", {})
                for key, frame in local_frames.items():
                    if "parent" in frame:
                        frame["parent"] = f"{rank}/{frame['parent']}"
                    frames[f"{rank}/{key}"] = frame
                if not metadata:
                    metadata = data.copy()
                shift = (
                    data.get("baseTimeNanoseconds", 0)
                    - metadata.get("baseTimeNanoseconds", 0)
                ) / 1000
                pids, flow_ids = {}, {}
                label = path.name.split("-TP-", 1)[-1].split(".trace.json", 1)[0]
                for e in events:
                    if "pid" in e:
                        e["pid"] = (rank + 1) * 1_000_000 + pids.setdefault(
                            e["pid"], len(pids)
                        )
                    if "ts" in e and shift:
                        e["ts"] += shift
                    if "sf" in e:
                        e["sf"] = f"{rank}/{e['sf']}"
                    if "esf" in e:
                        e["esf"] = f"{rank}/{e['esf']}"
                    if e.get("ph") in ("s", "t", "f", "b", "e", "n", "S", "T", "F"):
                        for obj, key in [
                            (e, "id"),
                            *((e.get("id2", {}), k) for k in e.get("id2", {})),
                        ]:
                            if key in obj:
                                obj[key] = ((rank + 1) << 32) + flow_ids.setdefault(
                                    obj[key], len(flow_ids)
                                )
                    if e.get("ph") == "M" and e.get("name") in (
                        "process_name",
                        "thread_name",
                    ):
                        args = e.get("args", {})
                        args["name"] = f"TP-{label} / {args.get('name','')}"
                write_events(out, events, first=first)
                if events:
                    first = False
            if devices:
                metadata["deviceProperties"] = devices
            if frames:
                metadata["stackFrames"] = frames
            out.write(b"]")
            if metadata:
                out.write(b"," + orjson.dumps(metadata)[1:])
            else:
                out.write(b"}")
        os.replace(tmp, destination)


def publish_rank_trace(path, merge_id, expected_ranks, output_name):
    """The last publisher merges. A PP-wide blocking barrier could deadlock."""
    import fcntl

    path = Path(path)
    journal = path.parent / f".{merge_id}.ranks"
    with journal.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        names = [orjson.loads(line) for line in f]
        if path.name in names:
            return
        names.append(path.name)
        f.write(orjson.dumps(path.name).decode() + "\n")
        f.flush()
        if len(names) == expected_ranks:
            destination = path.parent / output_name
            _merge([path.parent / name for name in names], destination)
            journal.unlink()
            return destination
