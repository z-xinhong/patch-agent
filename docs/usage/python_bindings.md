# Python bindings

Use the same `Session` class as the terminal and Web interfaces.

```python
from pathlib import Path

from minisweagent.run.utilities.workbench_session import Session, get_workbench_config

config = get_workbench_config(["workbench.tools.read_only=true"])
session = Session(Path.cwd(), config)
try:
    session.start("Identify the test entry points.")
    session.worker.join()
    print(session.view())
finally:
    session.cleanup()
```

See the [runtime guide](../advanced/control_flow.md) for the responsibilities of each class.
