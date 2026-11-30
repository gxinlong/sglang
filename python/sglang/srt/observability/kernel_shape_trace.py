"""Associate one rank's native Kineto kernel events with observed tensor inputs."""

from bisect import bisect_right
from collections import Counter, defaultdict

import orjson

SCOPE_PREFIX = "sglang::kernel_shape_scope "
EXPERT_SNAPSHOT = "sglang::snapshot_expert_problem_sizes"


def _text(value):
    # Perfetto displays a compact argument even for large per-expert arrays.
    return orjson.dumps(value).decode()


def _tensors(value, path=""):
    if isinstance(value, dict) and "shape" in value and "dtype" in value:
        yield path, value
    elif isinstance(value, (dict, list)):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for k, v in items:
            yield from _tensors(v, f"{path}.{k}" if path else str(k))


def _has_shapes(op):
    if op is None:
        return False
    args = op.get("args", {})
    return any(
        d
        or t.startswith("c10::")
        or t
        in {
            "float",
            "double",
            "long int",
            "int",
            "short int",
            "char",
            "unsigned char",
            "signed char",
            "bool",
        }
        for d, t in zip(args.get("Input Dims", []), args.get("Input type", []))
    )


def _call_tree(events):
    threads = defaultdict(list)
    ops = {}
    launches = defaultdict(list)
    for event in events:
        if event.get("ph") != "X":
            continue
        cat = event.get("cat")
        args = event.get("args", {})
        if cat in ("cpu_op", "user_annotation"):
            threads[event["pid"], event["tid"]].append(event)
            ext = args.get("External id")
            if cat == "cpu_op" and ext:
                ops[ext] = event if ext not in ops else None if ext not in ops else None
        elif (
            cat in ("cuda_runtime", "cuda_driver")
            and args.get("correlation") is not None
        ):
            launches[args["correlation"]].append(event)

    index = {}
    parents = {}
    for key, group in threads.items():
        group.sort(key=lambda e: (e["ts"], -e["dur"]))
        stack = []
        for e in group:
            while stack and (
                e["ts"] >= stack[-1]["ts"] + stack[-1]["dur"]
                or e["ts"] + e["dur"] > stack[-1]["ts"] + stack[-1]["dur"] + 0.002
            ):
                stack.pop()
            if stack:
                parents[id(e)] = stack[-1]
            stack.append(e)
        index[key] = ([e["ts"] for e in group], group)
    return ops, launches, index, parents


def _enclosing(launch, index, parents):
    if launch is None:
        return
    times, group = index.get((launch["pid"], launch["tid"]), ([], []))
    pos = bisect_right(times, launch["ts"]) - 1
    event = group[pos] if pos >= 0 else None
    end = launch["ts"] + launch["dur"]
    while event is not None:
        if end <= event["ts"] + event["dur"] + 0.002:
            yield event
        event = parents.get(id(event))


def annotate_kernel_shapes(events, records, ranks):
    """Annotate in place before merging. IDs are local to a Kineto session."""
    ops, launches, index, parents = _call_tree(events)
    coverage = Counter()
    for kernel in events:
        if kernel.get("cat") != "kernel" or kernel.get("ph") != "X":
            continue
        args = kernel.setdefault("args", {})
        ann = args["sglang_shape"] = dict(
            ranks, shape_provenance="unresolved", shape_source_op=""
        )
        candidates = launches.get(args.get("correlation"), ())
        # CUPTI can report both runtime and driver for a single nested launch.
        launch = None
        if len({(e["pid"], e["tid"]) for e in candidates}) == 1:
            launch = min(candidates, key=lambda e: e["dur"])
            if any("graphlaunch" in e["name"].lower() for e in candidates):
                ann["unresolved_reason"] = "cuda_graph_replay"
                coverage["unresolved"] += 1
                continue
        op = ops.get(args.get("External id"))
        provenance = "operator_input"
        if not _has_shapes(op) and launch:
            op = ops.get(launch["args"].get("External id"))
            provenance = "launch_operator_input"
        scopes = {}
        for node in _enclosing(launch, index, parents):
            name = node["name"]
            if name.startswith(SCOPE_PREFIX):
                rec = records.get(name[len(SCOPE_PREFIX) :])
                if rec:
                    scopes.setdefault(rec["kind"], rec)
            elif name == EXPERT_SNAPSHOT:
                ann["profiling_instrumentation"] = "expert descriptor snapshot"
            elif (
                not _has_shapes(op)
                and node.get("cat") == "cpu_op"
                and _has_shapes(node)
            ):
                op, provenance = node, "enclosing_operator_input"
        for kind, rec in scopes.items():
            label = "triton_launch" if kind == "triton" else kind
            ann[label] = rec["name"]
            ann[label + "_inputs"] = _text(rec["inputs"])
            if rec.get("parameters"):
                ann[label + "_parameters"] = _text(rec["parameters"])
        expert = scopes.get("wrapper", {}).get("expert_gemm")
        if expert:
            splits = expert["M_per_expert"]
            ann.update(
                expert_token_splits=_text(splits),
                expert_count=len(splits),
                gemm_N=expert["N"],
                gemm_K=expert["K"],
                routed_rows=sum(splits),
                expert_shape_source="cutlass_w4a8_moe_mm.problem_sizes",
            )

        triton = scopes.get("triton")
        direct = (
            triton
            and kernel["name"] == triton["name"].rsplit(".", 1)[-1]
            and any(_tensors(triton["inputs"]))
        )
        if _has_shapes(op):
            src = op["args"]
            if direct:
                ann.update(
                    parent_operator=op["name"],
                    parent_operator_shapes=_text(src["Input Dims"]),
                    parent_operator_types=_text(src["Input type"]),
                )
            else:
                ann.update(
                    shape_provenance=provenance,
                    shape_source_op=op["name"],
                    input_shapes=_text(src["Input Dims"]),
                    input_types=_text(src["Input type"]),
                    input_strides=_text(src.get("Input Strides", [])),
                    shape_source_external_id=src.get("External id", 0),
                )
        if direct or ann["shape_provenance"] == "unresolved":
            choices = (
                (("triton", "triton_launch_input"),)
                if direct
                else (
                    ("wrapper", "wrapper_input"),
                    ("module", "module_input"),
                    ("triton", "triton_call_context"),
                )
            )
            for kind, provenance in choices:
                rec = scopes.get(kind)
                tensors = dict(_tensors(rec["inputs"])) if rec else {}
                if tensors:
                    ann.update(
                        shape_provenance=provenance,
                        shape_source_op=rec["name"],
                        input_shapes=_text({k: v["shape"] for k, v in tensors.items()}),
                        input_types=_text({k: v["dtype"] for k, v in tensors.items()}),
                    )
                    break
        coverage[ann["shape_provenance"]] += 1
    return coverage
