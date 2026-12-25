import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from orders import export_orders, list_orders

orders = [{"id": "A-1"}, {}, {"id": "B,2"}]
assert list(csv.reader(io.StringIO(export_orders(orders)))) == [
    ["order_ref"], ["A-1"], ["--"], ["B,2"],
]
assert list_orders(orders) == orders
print("Legacy CSV contract passed.")
