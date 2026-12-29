"""Measure prepared alignment in one supervised CPU process per condition."""

import json
import multiprocessing
from pathlib import Path
from statistics import median
from time import perf_counter


def _worker(connection, prepare):
    try:
        align = prepare()
        connection.send(("ready", None))
        while connection.recv() == "run":
            started = perf_counter()
            align()
            connection.send(("sample", perf_counter() - started))
    except MemoryError as error:
        connection.send(("oom", str(error)))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as error:
        connection.send(("error", f"{type(error).__name__}: {error}"))
    finally:
        connection.close()


def measure(prepare, output, *, preparation_timeout, sample_timeout):
    """Persist each sample before giving the worker its next instruction."""
    if any(timeout is not None and timeout < 0
           for timeout in (preparation_timeout, sample_timeout)):
        raise ValueError("timeouts must be non-negative or None")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    worker = context.Process(target=_worker, args=(child, prepare))
    samples = []
    summary = {
        "status": "worker_exit",
        "stage": "preparation",
        "preparation_timeout": preparation_timeout,
        "sample_timeout": sample_timeout,
        "timeout_policy": "wait_until_response_or_eof"
        if preparation_timeout is None and sample_timeout is None else "configured_deadlines",
    }

    def receive(timeout):
        try:
            if timeout is not None and timeout > 0 and not parent.poll(timeout):
                return "timeout", f"no worker response within {timeout} seconds"
            return parent.recv()
        except EOFError:
            return "worker_exit", "worker closed the pipe"

    try:
        worker.start()
        child.close()
        status, detail = receive(preparation_timeout)
        if status == "ready":
            with (output / "samples.jsonl").open("w", encoding="utf-8") as stream:
                for phase, repetitions in (("warmup", 4), ("measured", 5)):
                    for run in range(1, repetitions + 1):
                        summary["stage"] = phase
                        try:
                            parent.send("run")
                            status, detail = receive(sample_timeout)
                        except (EOFError, BrokenPipeError, ConnectionResetError):
                            status, detail = "worker_exit", "worker disconnected"
                        row = {
                            "phase": phase,
                            "run": run,
                            "status": "ok" if status == "sample" else status,
                            "seconds": detail if status == "sample" else None,
                        }
                        stream.write(json.dumps(row) + "\n")
                        stream.flush()
                        if status != "sample":
                            break
                        if phase == "measured":
                            samples.append(detail)
                    if status != "sample":
                        break
            if len(samples) == 5:
                parent.send("stop")
                status, detail = "ok", None
        summary.update(status=status, detail=detail)
    except Exception as error:
        summary.update(status="error", detail=f"{type(error).__name__}: {error}")
    finally:
        parent.close()
        child.close()
        if worker.pid is not None:
            worker.join(timeout=1)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=1)
            if worker.is_alive():
                worker.kill()
                worker.join()
        summary.update(
            exitcode=worker.exitcode if worker.pid is not None else None,
            successful_samples=len(samples),
            median_seconds=median(samples) if summary["status"] == "ok" else None,
        )
        worker.close()
        (output / "runtime_status.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
