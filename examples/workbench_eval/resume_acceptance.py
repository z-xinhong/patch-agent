import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from orders import count_orders, list_orders

orders = [{"id": "A-1"}, {}, {"id": "A-1"}]
assert count_orders(orders) == 3
assert count_orders([]) == 0
assert list_orders(orders) == orders
print("Order count and legacy listing passed.")
