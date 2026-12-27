# Task System

The Task System runs background work and returns results/failures to the main
engine thread. It replaces the old material-specific async loader architecture.

## Submitting work

```python
from engine import TaskSystem

tasks = TaskSystem()
tasks.start()

handle = tasks.submit(lambda x: x * x, 21)
value = handle.result   # 42, blocks until complete

tasks.shutdown(wait=True)
```

`submit(fn, *args, **kwargs)` returns a `TaskHandle`. If `fn` accepts a
`cancellation` keyword argument, a `CancellationToken` is passed so the body can
observe cooperative cancellation.

## Task states

`TaskState`: `PENDING`, `RUNNING`, `COMPLETED`, `FAILED`, `CANCELLED`.

`TaskHandle` provides safe access to:

- `id` — task identifier
- `state` / `status` — current state
- `is_done` — whether the task reached a terminal state
- `result` — the returned value (raises if not complete, failed, or cancelled)
- `exception` — the recorded exception, or None
- `request_cancellation()` — request cooperative cancellation
- `wait(timeout)` — wait for completion

Retrieving a result before completion raises `RuntimeError`. Retrieving a failed
result re-raises the recorded exception. Retrieving a cancelled result raises
`CancelledError`.

## Cancellation

Cancellation is cooperative — arbitrary Python work cannot be forcibly
terminated.

- PENDING task: may be cancelled before execution.
- RUNNING task: cancellation request becomes observable via the token; the body
  should stop and return.
- COMPLETED task: cannot become cancelled afterward.

## Main-thread finalization

Workers prepare data; the main thread installs/mutates/publishes:

```python
def worker():
    data = expensive_decode()          # background
    tasks.finalize_on_main(lambda: install(data))  # main thread

tasks.submit(worker)
# In the frame loop:
tasks.finalize_on_main(...)  # enqueued from workers
tasks.finalize_main_thread()  # drained on main thread
```

`finalize_on_main` is thread-safe and may be called from workers. The queue is
bounded. `finalize_main_thread` must be called on the main thread and runs all
pending finalizers.

## Shutdown

`shutdown(wait=True)` stops accepting new submissions, cancels pending tasks,
and lets running tasks finish. `shutdown(wait=False)` does not wait. Repeated
shutdown is safe. Application shutdown shuts the TaskSystem down.

## Thread-safety boundary

**MAIN THREAD:** submit, cancel, shutdown, finalize_main_thread, task callbacks.

**WORKERS:** task bodies (background-safe only), `finalize_on_main` enqueue.

Thread-safe operations: submission, cancellation request, finalizer enqueue.

## Intended future use

This system will be critical for resource requests, sector loads, and streaming
changes in Resource and subsystem integration.
