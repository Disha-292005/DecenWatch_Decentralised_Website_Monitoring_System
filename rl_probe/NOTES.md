# Audit Notes: Website Monitoring, Probing, and Epoch Alignment

This document details the audit of probing parameters, timeout and retry logic, report generation, epoch alignment, and per-target state tracking in `node_service/src/website_monitor.py`.

---

## 1. Probe Interval, Timeout, and Retries (`node_service/src/website_monitor.py`)

### A. Monitor Configuration
- **Class**: `WebsiteMonitor.__init__` (`website_monitor.py:131-144`):
  ```python
  def __init__(self, interval: int = 60, timeout: int = 2, max_retries: int = 3):
      self.interval = interval
      self.timeout = aiohttp.ClientTimeout(total=timeout)
      self.max_retries = max_retries
      self.session = None
      self.node_id = None
  ```
  - **Default Interval**: 60 seconds (`interval = 60`, line 131, 139).
  - **Default Client Timeout**: 2.0 seconds (`timeout = 2`, stored in `self.timeout = aiohttp.ClientTimeout(total=timeout)`, line 131, 140).
  - **Default Max Retries**: 3 attempts (`max_retries = 3`, line 131, 141).

### B. HTTP Probe Execution and Per-Probe Retries
- **Function**: `_check_http_request` (`website_monitor.py:393-446`):
  - Retries up to `self.max_retries = 3` attempts in a loop (`for attempt in range(self.max_retries):`, line 413).
  - Request Timeout Override: `aiohttp.ClientTimeout(total=15)` (line 417) overrides the session's 2.0s total timeout for individual HTTP GET requests.
  - Exponential Backoff: `await asyncio.sleep(2 ** attempt)` (line 437, 444) sleeps 1s after attempt 0, 2s after attempt 1 before retrying on `asyncio.TimeoutError` or exception.
  - Returns `http_status`, `response_time_ms`, `content`, `response_headers`, and `error`.

### C. Monitoring Scheduler
- **Class**: `MonitoringScheduler` (`website_monitor.py:666-742`):
  - Configured with `interval: int = 60` (line 669).
  - Periodic Loop: `while self.running:` iterates over assigned websites, monitors them concurrently via `asyncio.gather(*tasks)` (`website_monitor.py:564-567`), then sleeps for the fixed interval:
    ```python
    await asyncio.sleep(self.interval)  # line 737
    ```
  - Error backoff: sleeps 5 seconds (`await asyncio.sleep(5)`, line 741) if an exception occurs during a monitoring cycle.

---

## 2. Probe Checks and Report Generation (`website_monitor.py:168-358`)

- **Function**: `check_website(url)` (`website_monitor.py:168-358`):
  - Executes three separate checks:
    1. **DNS Resolution**: `_check_dns_resolution(parsed_url.netloc)` (`website_monitor.py:207, 372-391`).
    2. **HTTP GET Request**: `_check_http_request(url)` (`website_monitor.py:212, 393-446`).
    3. **SSL Certificate**: `_check_ssl_certificate(parsed_url.netloc)` (`website_monitor.py:222, 448-483`, 5.0s timeout).
  - Total latency calculation: `total_time = (time.time() - start_time) * 1000` (`website_monitor.py:233`).
  - Canonical Reachability & Status Synchronization (`website_monitor.py:317-334`):
    ```python
    is_failure = (
        results['status'] == 'error' or
        results.get('http_status') == 0 or
        results.get('http_status') is None or
        results.get('http_status') >= 400 or
        results.get('response_time_ms') is None or
        results.get('response_time_ms') < 0
    )
    results['is_reachable'] = not is_failure
    if is_failure:
        results['response_ms'] = -1.0
        results['response_time_ms'] = -1.0
    ```

---

## 3. How Probe Results Feed Reports and Epoch Alignment

### A. Signed Monitoring Report Generation
- **Function**: `_build_signed_report` (`website_monitor.py:495-531`):
  - Packages results into `MonitoringReport`:
    ```python
    report = MonitoringReport(
        url=url,
        response_ms=response_ms,
        status_code=status_code,
        ssl_valid=ssl_valid,
        content_hash=content_hash,
        is_reachable=is_reachable,
        epoch_id=current_epoch(),       # line 522
        timestamp=time.time(),          # line 523
        node_address=self.node_id or MY_NODE_ID or "unknown"
    )
    signed_report = NODE_SIGNER.sign_report(report)  # line 528
    ```
- **Epoch Alignment**:
  - `epoch_id` is assigned directly via `current_epoch()` (`website_monitor.py:522`, `get_current_epoch()` in line 115).
  - `current_epoch()` computes `int(time.time() // epoch_duration)` (default 60 seconds).
  - Monitoring reports are stamped with the epoch corresponding to the timestamp of the probe completion.
  - Upon cycle completion, `self.on_cycle_complete()` callback is invoked (`website_monitor.py:732`), which triggers gossip broadcast of the signed reports to peers and ingestion into `epoch_manager.py:507-533`.

---

## 4. Per-Target State Analysis

- **Absence of Per-Target State in `WebsiteMonitor`**:
  - `WebsiteMonitor` is strictly **stateless** with respect to individual target URLs.
  - `check_website(url)` does not record, track, or consult any history for `url`. It does not track rolling averages, consecutive failure counts, previous outage states, or response time trends.
- **Absence of Target State in `MonitoringScheduler`**:
  - `MonitoringScheduler` maintains only a global flat FIFO history:
    `self.results_history = []` (`website_monitor.py:683, 718-722`), capped at 1,000 entries across all websites combined.
  - The interval is completely static and uniform: all websites in `urls_to_monitor` are probed simultaneously every `self.interval` seconds (default 60s).
- **Implications for Adaptive Probing**:
  - Currently, every target is probed at the exact same fixed cadence regardless of whether it is completely stable, degraded, flapping, or experiencing an active outage.
  - There is no dynamic AIMD or confirmation probing policy on failure; a failed probe merely sleeps until the next scheduled 60-second cycle.

