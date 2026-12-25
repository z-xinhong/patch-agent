import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from orders import normalize_queue, ticket_key

assert normalize_queue("  OPS ") == "ops"
assert ticket_key({"number": 17, "queue": "  OPS "}) == "ops~17"
assert ticket_key({"number": 8, "queue": "  "}) == "general~8"
assert ticket_key({"number": 0}) == "general~0"
print("Ticket key contract passed.")
