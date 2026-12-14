# Async Runtime Work Architecture (NC-4B)

NC-4B adds a general asynchronous work primitive to the PyMordial Core.

## Responsibility split

Async work runs on background worker threads and returns results to the main
thread through an explicit completion handoff. The core TaskSystem (NC-1)
already provides this; NC-4B confirms it satisfies the async runtime work
requirements and documents the contract.

## Directory structure

```
engine/
    tasks/
        __init__.py
        handles.py       # TaskHandle + TaskState + CancelledError
        system.py        # TaskSystem + CancellationToken
tests/
    tasks/
```

## Layer boundaries

Async work is a Core primitive. Modules/Projects submit work through the
Application's TaskSystem. The core never mutates live ECS from workers.

## TaskSystem contract

- `submit(fn, *args, **kwargs)` — submit background work, returns a TaskHandle.
  If `fn` accepts a `cancellation` keyword, a CancellationToken is passed.
- `cancel(handle)` — request cooperative cancellation.
- `finalize_on_main(callback)` — enqueue a callback to run on the main thread.
- `finalize_main_thread()` — drain and run all pending main-thread callbacks
  (must be called on the main thread).
- `start()` / `shutdown(wait=True)` — lifecycle.

## Thread model

**MAIN THREAD:** submission, cancellation, finalization callbacks, finalize_main_thread.

**WORKERS:** task bodies only. Workers must not mutate live ECS or other
thread-affine engine state.

Thread-safe operations: task submission, cancellation request, finalizer enqueue.

## TaskHandle states

`PENDING` / `RUNNING` / `COMPLETED` / `FAILED` / `CANCELLED`. A handle exposes
its state, result, exception, and cooperative cancellation.

## Cancellation

Cancellation is cooperative. A running task body observes the token via
`cancellation.is_cancellation_requested`. Pending tasks can be cancelled
before execution. Completed/failed/cancelled tasks cannot be cancelled.

## What NC-4B Async does not implement

Distributed jobs, multiprocessing, coroutine framework replacement, dependency
graphs, priority schedulers, asset streaming policy, map streaming policy,
background GPU API calls, arbitrary ECS mutation from workers.

## Backend object isolation

No backend threading objects leak through the public API. All background work
is expressed through TaskHandle and CancellationToken.
