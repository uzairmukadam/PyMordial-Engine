# Developer Tools

Developer Tools aggregates public Core and Module state into an explicit debug
snapshot and provides a basic command model.

## Public API

`DebugSnapshot`, `DiagnosticRegistry`, `DeveloperConsole`, `CommandResult`,
`DeveloperModule`.

## Sources

Modules/Games register callbacks through `DiagnosticRegistry.register`. Sources
are isolated so one exception does not abort the snapshot. Registration is
deterministic and unregister/detach cleans ownership.

## Console

The console supports tokenized command callbacks and permitted CVar `get`/`set`
operations. It provides history and output text. It has no eval/exec or network
path.
