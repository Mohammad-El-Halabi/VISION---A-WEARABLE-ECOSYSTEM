import asyncio
import json
import time
import threading
import requests
from bleak import BleakScanner, BleakClient

BAND_NAME = "VISION_BAND"
BAND_SERVICE_UUID = "12345678-1234-1234-1234-123456789def"
BAND_DATA_CHAR_UUID = "12345678-1234-1234-1234-123456789df0"

API_BASE_URL = "http://217.154.201.27:9001/api"
API_DATA_ENDPOINT = f"{API_BASE_URL}/band-data"
API_ALERT_ENDPOINT = f"{API_BASE_URL}/band-alert"

SCAN_TIMEOUT = 10.0
RECONNECT_DELAY = 5.0
API_SEND_INTERVAL = 5.0
API_TIMEOUT = 10

THRESHOLDS = {
    "temp_low": 15.0,
    "temp_high": 35.0,
    "temp_critical_low": 10.0,
    "temp_critical_high": 40.0,
    "humidity_low": 20.0,
    "humidity_high": 80.0,
    "gsr_relaxed": 300,
    "gsr_normal": 1000,
    "gsr_elevated": 1500,
}


class HealthAnalyzer:
    def __init__(self, thresholds):
        self.thresholds = thresholds
        self.gsr_history = []
        self.history_max = 30

    def analyze(self, data):
        alerts = []
        severity = "normal"
        gsr = data.get("gsr", 0)
        temp = data.get("temp", 0)
        hum = data.get("hum", 0)
        stress = data.get("stress", "Unknown")

        if temp > 0:
            if temp < self.thresholds["temp_critical_low"]:
                alerts.append({"type": "temperature", "level": "critical",
                    "msg": f"CRITICAL: Environment very cold ({temp:.1f}C)"})
                severity = "critical"
            elif temp > self.thresholds["temp_critical_high"]:
                alerts.append({"type": "temperature", "level": "critical",
                    "msg": f"CRITICAL: Environment very hot ({temp:.1f}C)"})
                severity = "critical"
            elif temp < self.thresholds["temp_low"]:
                alerts.append({"type": "temperature", "level": "warning",
                    "msg": f"WARNING: Environment cold ({temp:.1f}C)"})
                if severity != "critical":
                    severity = "warning"
            elif temp > self.thresholds["temp_high"]:
                alerts.append({"type": "temperature", "level": "warning",
                    "msg": f"WARNING: Environment hot ({temp:.1f}C)"})
                if severity != "critical":
                    severity = "warning"

        if hum > 0:
            if hum > self.thresholds["humidity_high"]:
                alerts.append({"type": "humidity", "level": "warning",
                    "msg": f"WARNING: High humidity ({hum:.0f}%)"})
                if severity != "critical":
                    severity = "warning"
            elif hum < self.thresholds["humidity_low"]:
                alerts.append({"type": "humidity", "level": "warning",
                    "msg": f"WARNING: Low humidity ({hum:.0f}%)"})
                if severity != "critical":
                    severity = "warning"

        if gsr > 0:
            self.gsr_history.append(gsr)
            if len(self.gsr_history) > self.history_max:
                self.gsr_history.pop(0)

            if gsr >= self.thresholds["gsr_elevated"]:
                alerts.append({"type": "gsr", "level": "warning",
                    "msg": f"WARNING: Elevated stress detected (GSR={gsr})"})
                if severity != "critical":
                    severity = "warning"

        return {
            "severity": severity,
            "alerts": alerts,
            "data": {
                "gsr": gsr,
                "stress_level": stress,
                "temperature": round(temp, 1),
                "humidity": round(hum, 1),
            }
        }


class APIClient:
    def __init__(self, data_url, alert_url, timeout=10):
        self.data_url = data_url
        self.alert_url = alert_url
        self.timeout = timeout
        self.last_send_time = 0
        self.send_interval = API_SEND_INTERVAL

    def send_data(self, analysis):
        now = time.time()
        if now - self.last_send_time < self.send_interval:
            return
        self.last_send_time = now

        payload = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device": "VISION_BAND",
            "severity": analysis["severity"],
            "data": analysis["data"],
        }

        def _send():
            try:
                resp = requests.post(
                    self.data_url, json=payload,
                    timeout=self.timeout,
                    headers={"Content-Type": "application/json"}
                )
                if resp.status_code in (200, 201):
                    print(f"[BAND_API] Data sent (status={resp.status_code})")
                else:
                    print(f"[BAND_API] Data send failed (status={resp.status_code})")
            except requests.exceptions.ConnectionError:
                print("[BAND_API] Connection failed - server unreachable")
            except requests.exceptions.Timeout:
                print("[BAND_API] Request timed out")
            except Exception as e:
                print(f"[BAND_API] Error: {e}")

            if analysis["alerts"]:
                self._send_alerts(analysis["alerts"], payload["timestamp"])

        threading.Thread(target=_send, daemon=True).start()

    def _send_alerts(self, alerts, timestamp):
        for alert in alerts:
            if alert["level"] in ("critical", "warning"):
                try:
                    alert_payload = {
                        "timestamp": timestamp,
                        "device": "VISION_BAND",
                        "alert_type": alert["type"],
                        "level": alert["level"],
                        "message": alert["msg"],
                    }
                    resp = requests.post(
                        self.alert_url, json=alert_payload,
                        timeout=self.timeout,
                        headers={"Content-Type": "application/json"}
                    )
                    if resp.status_code in (200, 201):
                        print(f"[BAND_API] Alert sent: {alert['msg']}")
                    else:
                        print(f"[BAND_API] Alert failed (status={resp.status_code})")
                except Exception as e:
                    print(f"[BAND_API] Alert error: {e}")


class BandMonitor:
    def __init__(self):
        self.analyzer = HealthAnalyzer(THRESHOLDS)
        self.api = APIClient(API_DATA_ENDPOINT, API_ALERT_ENDPOINT)
        self.address = None
        self.connected = False
        self.running = False
        self.latest_data = {}
        self._thread = None

    def _on_notification(self, sender, data):
        try:
            json_str = data.decode('utf-8')
            parsed = json.loads(json_str)
            self.latest_data = parsed

            analysis = self.analyzer.analyze(parsed)

            d = analysis["data"]
            print(
                f"[BAND] GSR={d['gsr']} [{d['stress_level']}] "
                f"Temp={d['temperature']}C Hum={d['humidity']}% "
                f"[{analysis['severity'].upper()}]"
            )

            for alert in analysis["alerts"]:
                print(f"[BAND_ALERT] {alert['msg']}")

            self.api.send_data(analysis)

        except json.JSONDecodeError as e:
            print(f"[BAND] JSON parse error: {e}")
        except Exception as e:
            print(f"[BAND] Notification error: {e}")

    async def _scan(self):
        print(f"[BAND] Scanning for {BAND_NAME}...")
        try:
            devices = await BleakScanner.discover(timeout=SCAN_TIMEOUT)
            for device in devices:
                if device.name == BAND_NAME:
                    print(f"[BAND] Found {BAND_NAME} at {device.address}")
                    return device.address
            print(f"[BAND] {BAND_NAME} not found, retrying...")
            return None
        except Exception as e:
            print(f"[BAND] Scan error: {e}")
            return None

    async def _connect_and_listen(self):
        while self.running:
            try:
                if not self.address:
                    self.address = await self._scan()
                    if not self.address:
                        await asyncio.sleep(RECONNECT_DELAY)
                        continue

                print(f"[BAND] Connecting to {self.address}...")
                async with BleakClient(self.address) as client:
                    self.connected = True
                    print("[BAND] Connected to VISION_BAND")

                    await client.start_notify(
                        BAND_DATA_CHAR_UUID,
                        self._on_notification
                    )
                    print("[BAND] Subscribed to band data notifications")

                    while client.is_connected and self.running:
                        await asyncio.sleep(1.0)

                    print("[BAND] Band disconnected")
                    self.connected = False
                    self.address = None

            except Exception as e:
                print(f"[BAND] Connection error: {e}")
                self.connected = False
                self.address = None
                await asyncio.sleep(RECONNECT_DELAY)

    def _worker(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._connect_and_listen())
        except Exception as e:
            print(f"[BAND] Worker error: {e}")
        finally:
            loop.close()
            print("[BAND] Worker stopped")

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        print("[BAND] Monitor started (background thread)")

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        print("[BAND] Monitor stopped")


if __name__ == "__main__":
    print("=" * 50)
    print("  VISION Band Monitor")
    print("  Raspberry Pi 5 - Environment & Stress Monitor")
    print("  Sensors: GSR + DHT11")
    print("=" * 50)
    print()
    print(f"  Band device: {BAND_NAME}")
    print(f"  API endpoint: {API_BASE_URL}")
    print()
    print("  Thresholds:")
    print(f"    GSR: <{THRESHOLDS['gsr_relaxed']} relaxed, "
          f"<{THRESHOLDS['gsr_normal']} normal, "
          f">{THRESHOLDS['gsr_elevated']} stressed")
    print(f"    Room Temp: {THRESHOLDS['temp_low']}-{THRESHOLDS['temp_high']}C (normal)")
    print(f"    Humidity: {THRESHOLDS['humidity_low']}-{THRESHOLDS['humidity_high']}% (normal)")
    print()
    print("  Press Ctrl+C to stop")
    print("=" * 50)
    print()

    monitor = BandMonitor()
    monitor.start()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nShutting down...")
        monitor.stop()
