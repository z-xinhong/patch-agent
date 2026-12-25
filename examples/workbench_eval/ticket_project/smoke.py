from orders import normalize_queue

assert normalize_queue("  OPS ") == "ops"
