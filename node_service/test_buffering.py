"""
Test script to verify report buffering works correctly.
This simulates the race condition where reports arrive before public keys.
"""

import asyncio
import httpx
import json
import time
from datetime import datetime

async def test_buffering():
    """Test that reports from unregistered nodes are buffered"""
    
    # Assume node_1 is running on port 8001
    node1_url = "http://127.0.0.1:8001"
    
    print("=" * 70)
    print("Testing Report Buffering Fix")
    print("=" * 70)
    
    # Step 1: Send a report BEFORE registering (should be buffered)
    print("\n1. Sending report from fake_node_99 BEFORE registration...")
    
    fake_report = {
        "node_address": "fake_node_99",
        "timestamp": datetime.now().isoformat(),
        "epoch_id": 1,
        "website_url": "https://example.com",
        "status_code": 200,
        "response_time": 0.123,
        "is_available": True,
        "report_hash": "test_hash_123",
        "signature": "fake_signature_abc"
    }
    
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                f"{node1_url}/report",
                json=fake_report,
                headers={"X-Node-ID": "fake_node_99"},
                timeout=5.0
            )
            print(f"   Response: {response.status_code} - {response.json()}")
            
            if response.json().get("status") == "buffered":
                print("   ✅ Report was buffered as expected!")
            else:
                print("   ❌ Report was NOT buffered (unexpected)")
                
        except Exception as e:
            print(f"   ❌ Error sending report: {e}")
    
    print("\n2. Checking if 'accepting with caution' warning would have appeared...")
    print("   (Check node_1 logs - there should be NO such warning)")
    
    # Step 2: Register the fake node
    print("\n3. Registering fake_node_99 with public key...")
    
    registration_payload = {
        "node_id": "fake_node_99",
        "url": "http://127.0.0.1:9999",
        "public_key_hex": "fake_public_key_hex_for_testing"
    }
    
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                f"{node1_url}/peers/register",
                json=registration_payload,
                timeout=5.0
            )
            print(f"   Response: {response.status_code} - {response.json()}")
            
            if response.json().get("status") == "registered":
                print("   ✅ Node registered successfully!")
            else:
                print("   ❌ Registration failed")
                
        except Exception as e:
            print(f"   ❌ Error registering: {e}")
    
    print("\n4. Check node_1 logs for:")
    print("   - 'Buffered report from unregistered node fake_node_99'")
    print("   - 'Flushing X pending reports from fake_node_99'")
    print("   - 'Verified X pending reports from fake_node_99'")
    print("   - NO 'accepting with caution' warnings")
    
    print("\n" + "=" * 70)
    print("Test completed. Check logs above and node_1 logs for verification.")
    print("=" * 70)

if __name__ == "__main__":
    asyncio.run(test_buffering())
