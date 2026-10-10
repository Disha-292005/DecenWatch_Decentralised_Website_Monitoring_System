import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "node_service", "src"))
from website_monitor import get_node_role

for i in range(20):
    nid = f"node_{i+1}"
    role = get_node_role(nid)
    print(f"{nid:8s}: {role}")
