"""
Scale down from 50 to 20 nodes by identifying and terminating the 30 node processes running on ports 8025 to 8054.
"""
import subprocess
import re
import os
import sys

def get_pids_for_ports(ports):
    pids = set()
    try:
        # Run netstat to find PIDs of processes listening on specified ports
        output = subprocess.check_output("netstat -ano", shell=True).decode()
        for line in output.splitlines():
            # Look for lines containing local address with the port and status LISTENING
            for port in ports:
                # Matches Local Address containing :port and has a PID at the end
                pattern = rf":{port}\s+.*LISTENING\s+(\d+)"
                match = re.search(pattern, line)
                if match:
                    pids.add(int(match.group(1)))
    except Exception as e:
        print(f"Error checking netstat: {e}")
    return pids

def kill_process(pid):
    try:
        if sys.platform == "win32":
            subprocess.run(f"taskkill /F /PID {pid}", shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            os.kill(pid, 9)
        return True
    except Exception as e:
        print(f"Failed to kill PID {pid}: {e}")
        return False

def main():
    print("Scaling down from 50 to 20 nodes. Deleting 30 nodes (ports 8025 to 8054)...")
    ports_to_kill = list(range(8025, 8055))
    pids = get_pids_for_ports(ports_to_kill)
    
    if not pids:
        print("No running node processes found on ports 8025-8054.")
        return

    print(f"Found {len(pids)} unique processes running on these ports: {list(pids)}")
    killed_count = 0
    for pid in pids:
        print(f"Terminating process with PID {pid}...")
        if kill_process(pid):
            killed_count += 1
            
    print(f"Successfully scaled down: terminated {killed_count} node processes.")
    print("Nodes on ports 8005-8024 (20 nodes) remain active.")

if __name__ == "__main__":
    main()
