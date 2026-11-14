"""
Website Monitoring Module
Monitors websites for HTTP status, response time, SSL, DNS, and content
Now emits cryptographically signed MonitoringReport objects
Supports honest and malicious node modes for testing
"""

import asyncio
import aiohttp
import ssl
import dns.resolver
import hashlib
import time
import logging
import os
import certifi
import random
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse
from datetime import datetime
import json

# NODE_MODE can be 'honest' or 'malicious' (set via environment variable or code)
NODE_MODE = os.environ.get('NODE_MODE', 'honest').lower()

def get_current_epoch():
    """Get current epoch ID"""
    duration = int(os.environ.get("EPOCH_DURATION", os.environ.get("MONITORING_INTERVAL", "60")))
    return int(time.time() // duration)

def get_latest_results():
    """Get latest monitoring results (module-level function)"""
    return {}  # Return empty dict for now

# Import signed report system (Phase 1)
from monitoring_report import MonitoringReport, NodeSigner, current_epoch

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Create ONE signer at module level (persists across calls)
NODE_SIGNER = NodeSigner()

# MY_NODE_ID will be set from node_config in main.py
MY_NODE_ID = None

def get_node_role(node_id: Optional[str]) -> str:
    if not node_id:
        return os.environ.get('NODE_MODE', 'honest').lower()
    
    # Allow explicit environment override per node (e.g. NODE_ROLE_NODE_4=malicious)
    env_override = os.environ.get(f"NODE_ROLE_{node_id.upper()}") or os.environ.get("NODE_ROLE")
    if env_override:
        return env_override.lower()
    
    import random
    rng = random.Random(42)
    ports = list(range(8005, 8025))
    shuffled_ports = ports.copy()
    rng.shuffle(shuffled_ports)
    
    try:
        node_suffix = node_id.split('_')[-1]
        raw_num = int(node_suffix)
        port = raw_num + 8004 if raw_num <= 24 else raw_num
        if port in shuffled_ports:
            idx = shuffled_ports.index(port)
            if idx < 3:
                return 'anomalous_malicious'
            elif idx < 5:
                return 'sleeper_malicious'
            else:
                return 'honest'
    except Exception:
        pass
        
    h = int(hashlib.sha256(node_id.encode()).hexdigest(), 16)
    if (h % 100) < 25:
        return 'anomalous_malicious' if ((h // 100) % 100) < 70 else 'sleeper_malicious'
    return 'honest'

def set_node_id(node_id: str):
    """Set the node ID from main.py configuration"""
    global MY_NODE_ID
    MY_NODE_ID = node_id
    logger.info(f"WebsiteMonitor initialized with node_id: {MY_NODE_ID}")
    logger.info(f"Node public key: {NODE_SIGNER.public_key_hex[:16]}...")

_CACHED_MODEL_HASH = None

def get_candidate_model_hash() -> str:
    global _CACHED_MODEL_HASH
    if _CACHED_MODEL_HASH is not None:
        return _CACHED_MODEL_HASH
    for base in [
        os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'candidate_v3')),
        os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'candidate_v3')),
        os.path.abspath(os.path.join(os.getcwd(), 'models', 'candidate_v3'))
    ]:
        m_file = os.path.join(base, 'model_v3.joblib')
        c_file = os.path.join(base, 'calibrator_v3.joblib')
        if os.path.isfile(m_file) and os.path.isfile(c_file):
            try:
                h = hashlib.sha256(open(m_file, 'rb').read() + open(c_file, 'rb').read()).hexdigest()
                _CACHED_MODEL_HASH = h
                return _CACHED_MODEL_HASH
            except Exception:
                pass
    _CACHED_MODEL_HASH = ""
    return _CACHED_MODEL_HASH

def _build_signed_report(url: str, response_ms: float, status_code: int, 
                        ssl_valid: bool, body: str, is_reachable: bool) -> MonitoringReport:
    """
    Build and sign a MonitoringReport from monitoring results
    
    Args:
        url: Monitored URL
        response_ms: Response time in milliseconds
        status_code: HTTP status code
        ssl_valid: Whether SSL certificate is valid
        body: Response body content
        is_reachable: Whether website was reachable
        
    Returns:
        Signed MonitoringReport ready for P2P broadcast
    """
    # Calculate content hash
    content_hash = hashlib.sha256(body.encode()).hexdigest() if body else ""
    
    # Create report
    global MY_NODE_ID
    node_address = MY_NODE_ID or f"node_unknown:{os.getpid()}"
    
    m_hash = get_candidate_model_hash()
    report = MonitoringReport(
        url=url,
        epoch_id=get_current_epoch(),
        response_ms=response_ms,
        status_code=status_code,
        ssl_valid=ssl_valid,
        content_hash=content_hash,
        is_reachable=is_reachable,
        node_address=node_address,
        metadata={"model_hash": m_hash} if m_hash else None
    )
    
    # Sign the report
    return NODE_SIGNER.sign_report(report)


class WebsiteMonitor:
    """Website monitoring service with comprehensive checks"""
    
    def __init__(self, interval: int = 60, timeout: int = 2, max_retries: int = 3):
        """
        Initialize website monitor
        
        Args:
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
        """
        self.interval = interval
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.max_retries = max_retries
        self.session = None
        self.node_id = None

    def set_node_id(self, node_id: str):
        """Set the node ID"""
        self.node_id = node_id

        
    async def __aenter__(self):
        """Async context manager entry"""
        connector = aiohttp.TCPConnector(
            limit=100,
            limit_per_host=10,
            ssl=ssl.create_default_context(cafile=certifi.where())
        )
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=self.timeout
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if self.session:
            await self.session.close()
    
    async def check_website(self, url: str) -> Dict:
        """
        Perform comprehensive website monitoring
        
        Args:
            url: Website URL to monitor
            
        Returns:
            Dictionary with monitoring results (spec-compliant format)
        """
        start_time = time.time()
        
        role = get_node_role(self.node_id or MY_NODE_ID)
        is_malicious = role in ['malicious', 'sleeper_malicious']
        
        try:
            # Parse URL
            parsed_url = urlparse(url)
            if not parsed_url.scheme or not parsed_url.netloc:
                raise ValueError("Invalid URL format")
            
            # Initialize results with SPEC-COMPLIANT keys
            results = {
                'url': url,
                'timestamp': datetime.now().isoformat(),
                'status': 'error',
                'http_status': None,
                'response_time_ms': None,
                'ssl_valid': None,
                'dns_resolution_time_ms': None,
                'content': None,  # ADDED: Full content
                'content_hash': None,
                'total_time_ms': None,  # ADDED: Total time including DNS + HTTP
                'error': None,
                'checks_performed': [],
                'node_mode': role
            }
            
            # DNS resolution check
            dns_time = await self._check_dns_resolution(parsed_url.netloc)
            results['dns_resolution_time_ms'] = dns_time
            results['checks_performed'].append('dns')
            
            # HTTP request check
            http_results = await self._check_http_request(url)
            results['http_status'] = http_results.get('http_status')
            results['response_time_ms'] = http_results.get('response_time_ms')
            results['content'] = http_results.get('content')
            results['error'] = http_results.get('error')
            results['checks_performed'].append('http')
            
            # SSL check (if HTTPS)
            if parsed_url.scheme == 'https':
                http_success = results.get('http_status') and 200 <= results['http_status'] < 400
                ssl_result = await self._check_ssl_certificate(parsed_url.netloc)
                results['ssl_valid'] = ssl_result or http_success
                results['checks_performed'].append('ssl')
            
            # Content hash calculation
            if results.get('content'):
                content_hash = self._calculate_content_hash(results['content'])
                results['content_hash'] = content_hash
                results['checks_performed'].append('content_hash')
            
            # Calculate total response time (DNS + HTTP)
            total_time = (time.time() - start_time) * 1000
            results['total_time_ms'] = total_time
            
            # Set overall status - accept all 2xx and 3xx as success
            if results['http_status'] and 200 <= results['http_status'] < 400:
                results['status'] = 'success'
            
            # Apply natural noise uniformly to all nodes (+/- 2% random variation)
            if results['response_time_ms'] is not None and results['response_time_ms'] > 0:
                results['response_time_ms'] *= random.uniform(0.98, 1.02)
            if results['total_time_ms'] is not None and results['total_time_ms'] > 0:
                results['total_time_ms'] *= random.uniform(0.98, 1.02)

            # Flaky honest node: 15% random network dropouts (10-20% range)
            if role in ['flaky_honest', 'honest_15pct']:
                if results['status'] == 'success' and random.random() < 0.15:
                    results['http_status'] = 500
                    results['status'] = 'error'
                    results['error'] = 'Transient network error (15% injected failure)'
                    logger.warning(f"[FLAKY HONEST] Injected 15% network failure for {url}")

            # Subtle / Anomalous malicious behavior: 3-10% elevated latency, 3-10% failure rate
            if role in ['anomalous_malicious', 'subtle_malicious']:
                if results['response_time_ms'] is not None and results['response_time_ms'] > 0:
                    results['response_time_ms'] *= (1.0 + random.uniform(0.03, 0.10))
                if results['total_time_ms'] is not None and results['total_time_ms'] > 0:
                    results['total_time_ms'] *= (1.0 + random.uniform(0.03, 0.10))
                
                # Force failure with 3-10% probability
                if results['status'] == 'success' and random.random() < random.uniform(0.03, 0.10):
                    results['http_status'] = 500
                    results['status'] = 'error'
                    results['error'] = 'Connection reset by peer (simulated subtle anomaly)'
                    logger.warning(f"[SUBTLE MALICIOUS] Forced subtle request failure for {url}")
            
            # BLATANT MALICIOUS NODE BEHAVIOR: Generate false reports (always lies)
            if is_malicious and results['status'] == 'success':
                # Force failure/anomaly for simulation speed
                malicious_type = random.choice(['down', 'slow', 'ssl_invalid'])
                
                if malicious_type == 'down':
                    results['http_status'] = 0
                    results['status'] = 'error'
                    results['error'] = 'Fake: reported as down'
                    logger.warning(f"[{role.upper()}] Reporting {url} as DOWN (actually UP)")
                    
                elif malicious_type == 'slow':
                    fake_time = random.uniform(10000, 20000) # Extremely slow
                    results['response_time_ms'] = fake_time
                    results['status'] = 'success'
                    logger.warning(f"[{role.upper()}] Reporting inflated response time for {url}: {fake_time:.0f}ms")
                    
                elif malicious_type == 'ssl_invalid':
                    results['ssl_valid'] = False
                    results['status'] = 'success'
                    logger.warning(f"[{role.upper()}] Reporting SSL invalid for {url}")

            # FAULTY NODE BEHAVIOR: Intermittent failures ~50% of the time
            elif role == 'faulty':
                if random.random() < 0.5:  # 50% chance of fault
                    fault_type = random.choice(['down', 'slow', 'slow'])
                    if fault_type == 'down':
                        results['http_status'] = 0
                        results['status'] = 'error'
                        results['error'] = 'Faulty: intermittent failure'
                        logger.warning(f"[FAULTY NODE] Reporting {url} as DOWN (intermittent)")
                    else:
                        results['response_time_ms'] = random.uniform(5000, 12000)
                        logger.warning(f"[FAULTY NODE] Reporting high latency for {url}")

            # SUSPICIOUS NODE BEHAVIOR: Subtle anomalies ~25% of the time
            elif role == 'suspicious':
                if random.random() < 0.25:  # 25% chance of subtle anomaly
                    anomaly_type = random.choice(['slow', 'ssl_invalid'])
                    if anomaly_type == 'slow':
                        results['response_time_ms'] = random.uniform(3000, 7000)
                        logger.warning(f"[SUSPICIOUS NODE] Slightly inflated latency for {url}")
                    elif anomaly_type == 'ssl_invalid':
                        results['ssl_valid'] = False
                        logger.warning(f"[SUSPICIOUS NODE] Occasional fake SSL failure for {url}")


            logger.info(f"Monitoring completed for {url}: {results['status']} (mode: {role})")
            
            # Canonical synchronization: set response_ms, status_code, and is_reachable ONCE from final values
            is_failure = (
                results['status'] == 'error' or
                results.get('http_status') == 0 or
                results.get('http_status') is None or
                results.get('http_status') >= 400 or
                results.get('response_time_ms') is None or
                results.get('response_time_ms') < 0
            )
            
            results['is_reachable'] = not is_failure
            results['status_code'] = int(results['http_status']) if results.get('http_status') is not None else 0
            if is_failure:
                results['response_ms'] = -1.0
                results['response_time_ms'] = -1.0
            else:
                results['response_ms'] = float(results['response_time_ms'])

            # Return dict (not MonitoringReport dataclass)
            return results
            
        except Exception as e:
            logger.error(f"Error monitoring {url}: {e}")
            # Return a minimal error dict
            return {
                'url': url,
                'timestamp': datetime.now().isoformat(),
                'status': 'error',
                'status_code': 0,
                'http_status': 0,
                'is_reachable': False,
                'response_ms': -1.0,
                'response_time_ms': -1.0,
                'ssl_valid': False,
                'dns_resolution_time_ms': None,
                'content': '',
                'content_hash': '',
                'total_time_ms': (time.time() - start_time) * 1000,
                'error': str(e),
                'node_mode': role
            }

    def set_node_mode(self, mode: str):
        """
        Set the node mode (honest or malicious)
        
        Args:
            mode: 'honest' or 'malicious'
        """
        global NODE_MODE
        NODE_MODE = mode.lower()
        logger.warning(f"🚨 Node mode changed to: {NODE_MODE}")
        if NODE_MODE == 'malicious':
            logger.warning("🚨 This node will now generate FALSE reports!")
    
    async def _check_dns_resolution(self, hostname: str) -> Optional[float]:
        """Check DNS resolution time"""
        try:
            start_time = time.time()
            
            # Use asyncio-compatible DNS resolution
            loop = asyncio.get_event_loop()
            answers = await loop.run_in_executor(
                None, 
                lambda: dns.resolver.resolve(hostname, 'A')
            )
            
            resolution_time = (time.time() - start_time) * 1000
            logger.debug(f"DNS resolution for {hostname}: {resolution_time:.2f}ms")
            
            return resolution_time
            
        except Exception as e:
            logger.error(f"DNS resolution failed for {hostname}: {e}")
            return None
    
    async def _check_http_request(self, url: str) -> Dict:
        """Check HTTP request and get response details"""
        results = {
            'http_status': None,
            'response_time_ms': None,
            'content': None,
            'response_headers': {},
            'error': None
        }
        
        # Add proper headers to avoid bot detection
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
        }
        
        for attempt in range(self.max_retries):
            try:
                start_time = time.time()
                
                async with self.session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=15)) as response:
                    content = await response.text()
                    response_time = (time.time() - start_time) * 1000
                    
                    results.update({
                        'http_status': response.status,
                        'response_time_ms': response_time,
                        'content': content,
                        'response_headers': dict(response.headers),
                        'error': None
                    })
                    
                    logger.debug(f"HTTP request for {url}: {response.status} in {response_time:.2f}ms")
                    return results
                    
            except asyncio.TimeoutError:
                logger.warning(f"Timeout on attempt {attempt + 1} for {url}")
                if attempt == self.max_retries - 1:
                    results['error'] = 'Request timeout'
                else:
                    await asyncio.sleep(2 ** attempt)  # Exponential backoff
                
            except Exception as e:
                logger.warning(f"HTTP request error on attempt {attempt + 1} for {url}: {e}")
                if attempt == self.max_retries - 1:
                    results['error'] = str(e)
                else:
                    await asyncio.sleep(2 ** attempt)  # Exponential backoff
        
        return results
    
    async def _check_ssl_certificate(self, hostname: str) -> bool:
        """Check SSL certificate validity"""
        try:
            # Create SSL context with certifi certificate bundle
            context = ssl.create_default_context(cafile=certifi.where())
            context.check_hostname = True
            context.verify_mode = ssl.CERT_REQUIRED
            
            # Try to establish SSL connection with a reasonable timeout
            # Use a slightly longer timeout for SSL handshake
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(hostname, 443, ssl=context),
                timeout=5.0
            )
            
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            
            logger.debug(f"SSL certificate valid for {hostname}")
            return True
            
        except asyncio.TimeoutError:
            logger.warning(f"SSL certificate check timed out for {hostname}")
            return False
        except ssl.SSLCertVerificationError as e:
            logger.error(f"SSL Verification Error for {hostname}: {e}")
            return False
        except Exception as e:
            logger.debug(f"SSL certificate check failed for {hostname}: {e}")
            # If we're here, it might be a connectivity issue or port 443 blocked,
            # but the HTTP check might have already succeeded.
            return False
    
    def _calculate_content_hash(self, content: str) -> str:
        """Calculate SHA256 hash of content"""
        try:
            # Remove whitespace and normalize content for consistent hashing
            normalized_content = ' '.join(content.split())
            content_hash = hashlib.sha256(normalized_content.encode()).hexdigest()
            return content_hash
        except Exception as e:
            logger.error(f"Error calculating content hash: {e}")
            return ""
    
    def _build_signed_report(self, url: str, response_ms: float, status_code: int, 
                           ssl_valid: bool, body: str, is_reachable: bool) -> MonitoringReport:
        """
        Build a cryptographically signed monitoring report
        
        Args:
            url: Website URL
            response_ms: Response time in milliseconds
            status_code: HTTP status code
            ssl_valid: SSL validity
            body: Response body
            is_reachable: Whether site is reachable
            
        Returns:
            Signed MonitoringReport object
        """
        # Calculate content hash
        content_hash = self._calculate_content_hash(body) if body else ""
        
        # Create report
        m_hash = get_candidate_model_hash()
        report = MonitoringReport(
            url=url,
            response_ms=response_ms,
            status_code=status_code,
            ssl_valid=ssl_valid,
            content_hash=content_hash,
            is_reachable=is_reachable,
            epoch_id=current_epoch(),
            timestamp=time.time(),
            node_address=self.node_id or MY_NODE_ID or "unknown",
            metadata={"model_hash": m_hash} if m_hash else None
        )
        
        # Sign the report
        signed_report = NODE_SIGNER.sign_report(report)
        
        logger.debug(f"Created signed report for {url} (hash: {content_hash[:16]}...)")
        return signed_report
    
    async def monitor_websites_async(self, urls: List[str]) -> List[Dict]:
        """
        Monitor multiple websites concurrently (alias for monitor_multiple_websites)
        """
        return await self.monitor_multiple_websites(urls)

    async def monitor_multiple_websites(self, urls: List[str]) -> List[Dict]:
        """
        Monitor multiple websites concurrently
        
        Args:
            urls: List of website URLs to monitor
            
        Returns:
            List of monitoring results (dicts with spec-compliant keys)
        """
        logger.info(f"Starting monitoring of {len(urls)} websites")
        
        # Ensure session is created
        if not self.session:
            connector = aiohttp.TCPConnector(
                limit=100,
                limit_per_host=10,
                ssl=ssl.create_default_context()
            )
            self.session = aiohttp.ClientSession(
                connector=connector,
                timeout=self.timeout
            )
        
        # Create tasks for concurrent monitoring
        tasks = [self.check_website(url) for url in urls]
        
        # Wait for all tasks to complete
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Error monitoring {urls[i]}: {result}")
                processed_results.append({
                    'url': urls[i],
                    'timestamp': datetime.now().isoformat(),
                    'status': 'error',
                    'http_status': 0,
                    'response_time_ms': -1,
                    'ssl_valid': False,
                    'dns_resolution_time_ms': None,
                    'content': '',
                    'content_hash': '',
                    'total_time_ms': 0,
                    'error': str(result)
                })
            else:
                # Already a dict with correct keys
                processed_results.append(result)

        success_count = sum(1 for r in processed_results if r.get('status') == 'success')
        logger.info(f"Monitoring completed: {success_count}/{len(urls)} successful")

        return processed_results
    
    def extract_monitoring_features(self, results: List) -> Dict:
        """
        Extract features for ML model from monitoring results

        Args:
            results: List of monitoring results (dicts with spec-compliant keys)

        Returns:
            Dictionary with extracted features
        """
        if not results:
            return {
                'avg_response_ms': 0,
                'ssl_valid_rate': 0,
                'content_match_rate': 0,
                'stale_report_rate': 0,
                'false_report_rate': 0
            }

        # Results are already dicts with correct keys
        # Calculate average response time
        response_times = [r.get('response_time_ms', 0) for r in results if r.get('response_time_ms') and r.get('response_time_ms') > 0]
        avg_response_ms = sum(response_times) / len(response_times) if response_times else 0

        # Calculate SSL valid rate
        ssl_checks = [r for r in results if 'ssl_valid' in r]
        ssl_valid_count = sum(1 for r in ssl_checks if r.get('ssl_valid') is True)
        ssl_valid_rate = ssl_valid_count / len(ssl_checks) if ssl_checks else 1.0

        # Calculate content match rate
        content_hashes = [r.get('content_hash') for r in results if r.get('content_hash')]
        if len(content_hashes) > 1:
            unique_hashes = set(content_hashes)
            most_common_hash = max(set(content_hashes), key=content_hashes.count)
            match_count = content_hashes.count(most_common_hash)
            content_match_rate = match_count / len(content_hashes)
        else:
            content_match_rate = 1.0
        
        # Calculate stale report rate
        current_time = datetime.now()
        stale_threshold = 300  # 5 minutes
        def _parse_ts(r):
            ts = r.get('timestamp', 0)
            try:
                return datetime.fromisoformat(ts) if isinstance(ts, str) else datetime.fromtimestamp(float(ts))
            except Exception:
                return None
        
        stale_count = sum(
            1 for r in results
            if (t := _parse_ts(r)) and (current_time - t).total_seconds() > stale_threshold
        )
        stale_report_rate = stale_count / len(results) if results else 0
        
        # Calculate false report rate
        false_count = sum(1 for r in results if r.get('status') == 'error')
        false_report_rate = false_count / len(results) if results else 0
        
        features = {
            'avg_response_ms': avg_response_ms,
            'ssl_valid_rate': ssl_valid_rate,
            'content_match_rate': content_match_rate,
            'stale_report_rate': stale_report_rate,
            'false_report_rate': false_report_rate
        }
        
        logger.debug(f"Extracted features: {features}")
        return features

class MonitoringScheduler:
    """Scheduler for periodic website monitoring"""
    
    def __init__(self, monitor: WebsiteMonitor, websites: List[str], interval: int = 60, on_cycle_complete=None):
        """
        Initialize monitoring scheduler
        
        Args:
            monitor: WebsiteMonitor instance
            websites: List of websites to monitor
            interval: Monitoring interval in seconds
            on_cycle_complete: Callback function to call after each monitoring cycle
        """
        self.monitor = monitor
        self.websites = websites
        self.interval = interval
        self.running = False
        self.results_history = []
        self.on_cycle_complete = on_cycle_complete  # Callback function
        
    async def start_monitoring(self):
        """Start periodic monitoring"""
        self.running = True
        logger.info(f"Starting periodic monitoring every {self.interval} seconds")
        
        while self.running:
            try:
                # Dynamic Sharding: only monitor URLs assigned to this node's shard
                urls_to_monitor = self.websites
                try:
                    try:
                        from .epoch_manager import get_epoch_manager
                    except ImportError:
                        from epoch_manager import get_epoch_manager
                    em = get_epoch_manager()
                    if em and em.shard_manager:
                        status = em.shard_manager.get_shard_status()
                        shard_id = status.get("assignment", {}).get(em.node_id)
                        if shard_id is None:
                            import hashlib
                            h = int(hashlib.sha256(em.node_id.encode()).hexdigest(), 16)
                            shard_id = h % 5
                        
                        urls_to_monitor = em.shard_manager.get_shard_urls(shard_id, self.websites)
                        logger.info(f"Node {em.node_id} (Shard {shard_id}) monitoring subset: {urls_to_monitor}")
                except Exception as e:
                    logger.debug(f"Could not filter URLs by shard: {e}")

                # Monitor assigned websites
                results = await self.monitor.monitor_multiple_websites(urls_to_monitor)
                
                # Store results
                self.results_history.extend(results)
                
                # Keep only last 1000 results to prevent memory issues
                if len(self.results_history) > 1000:
                    self.results_history = self.results_history[-1000:]
                
                # Extract features for ML
                features = self.monitor.extract_monitoring_features(results)
                
                logger.info(f"Monitoring cycle completed. Features: {features}")
                
                # Call callback if provided (Phase 2: triggers broadcast)
                if self.on_cycle_complete:
                    try:
                        await self.on_cycle_complete()
                    except Exception as e:
                        logger.error(f"Error in monitoring callback: {e}")
                
                # Wait for next cycle
                await asyncio.sleep(self.interval)
                
            except Exception as e:
                logger.error(f"Error in monitoring cycle: {e}")
                await asyncio.sleep(5)  # Short delay before retry
    
    def stop_monitoring(self):
        """Stop periodic monitoring"""
        self.running = False
        logger.info("Stopping periodic monitoring")
    
    def get_latest_results(self, limit: int = 100) -> List[Dict]:
        """Get latest monitoring results"""
        return self.results_history[-limit:]
    
    def get_features_for_ml(self) -> Dict:
        """Get features for ML model"""
        if not self.results_history:
            return {
                'avg_response_ms': 0,
                'ssl_valid_rate': 0,
                'content_match_rate': 0,
                'stale_report_rate': 0,
                'false_report_rate': 0
            }
        
        # Use recent results (last 100)
        recent_results = self.results_history[-100:]
        return self.monitor.extract_monitoring_features(recent_results)

# Standalone function for external use (main.py, tests)
def set_node_mode(mode: str):
    """
    Set the global node mode (honest or malicious)
    
    Args:
        mode: 'honest' or 'malicious'
    """
    global NODE_MODE
    NODE_MODE = mode.lower()
    logger.warning(f"🚨 Global node mode changed to: {NODE_MODE}")
    if NODE_MODE == 'malicious':
        logger.warning("🚨 This node will now generate FALSE reports!")

if __name__ == "__main__":
    # Test the website monitor
    async def test_monitor():
        websites = [
            "https://httpbin.org/status/200",
            "https://httpbin.org/delay/1",
            "https://google.com"
        ]
        
        async with WebsiteMonitor() as monitor:
            results = await monitor.monitor_multiple_websites(websites)
            
            print("Monitoring Results:")
            for result in results:
                print(f"URL: {result['url']}")
                print(f"Status: {result['status']}")
                print(f"HTTP Status: {result.get('http_status')}")
                print(f"Response Time: {result.get('response_time_ms')}ms")
                print(f"SSL Valid: {result.get('ssl_valid')}")
                print(f"Content Hash: {result.get('content_hash')}")
                print("-" * 50)
            
            # Extract features
            features = monitor.extract_monitoring_features(results)
            print(f"ML Features: {features}")
    
    asyncio.run(test_monitor())
