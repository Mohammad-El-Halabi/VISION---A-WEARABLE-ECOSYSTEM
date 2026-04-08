"""
===========================================================================
 DUAL SHOE BLE CONTROLLER for VISION Navigation System
 Manages LEFT and RIGHT shoe haptic feedback via BLE
 
 PRODUCTION v6.4.5 - Single event loop for both shoes
 
 FIX: Both shoes now share ONE asyncio event loop and ONE BLE scanner.
 The old design used two separate threads with two event loops, which
 caused the Pi's Bluetooth stack to block one shoe's scan when the
 other was connecting/connected. Now a single worker thread manages
 both connections, so both shoes can connect simultaneously.
===========================================================================
"""

import threading
import time
import logging
from bleak import BleakScanner, BleakClient
import asyncio

# BLE Configuration
SERVICE_UUID = "12345678-1234-1234-1234-123456789abc"
COMMAND_CHAR_UUID = "12345678-1234-1234-1234-123456789abd"

LEFT_SHOE_NAME = "VISION_LEFT_SHOE"
RIGHT_SHOE_NAME = "VISION_RIGHT_SHOE"

SCAN_TIMEOUT = 10.0
RECONNECT_DELAY = 3.0
MAX_RETRIES = 100
MAX_QUEUE_SIZE = 3
STATUS_CHECK_INTERVAL = 30.0


class DualShoeController:
    """
    Manages both LEFT and RIGHT shoe BLE connections from a single
    asyncio event loop. This avoids the Bluetooth stack conflict that
    occurs when two threads scan simultaneously on the Pi.
    """
    
    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)
        
        # Connection state
        self.left_client = None
        self.left_address = None
        self.left_connected = False
        
        self.right_client = None
        self.right_address = None
        self.right_connected = False
        
        # Command queues (thread-safe access via lock)
        self.left_queue = []
        self.right_queue = []
        self.lock = threading.Lock()
        
        # Worker
        self.running = False
        self.worker_thread = None
        self.last_status_time = 0.0
    
    def _log(self, level, msg):
        if self.logger:
            getattr(self.logger, level)(msg)
    
    async def _scan_for_shoes(self):
        """
        Single BLE scan that finds BOTH shoes at once.
        Returns (left_address, right_address) - either can be None.
        """
        left_addr = None
        right_addr = None
        
        try:
            devices = await BleakScanner.discover(timeout=SCAN_TIMEOUT)
            
            for device in devices:
                if device.name == LEFT_SHOE_NAME and not self.left_connected:
                    left_addr = device.address
                    self._log("info", f"[LEFT_SHOE] Found at {device.address}")
                elif device.name == RIGHT_SHOE_NAME and not self.right_connected:
                    right_addr = device.address
                    self._log("info", f"[RIGHT_SHOE] Found at {device.address}")
        except Exception as e:
            self._log("error", f"[DUAL_SHOE] Scan error: {e}")
        
        return left_addr, right_addr
    
    async def _connect_shoe(self, address, name):
        """Connect to a single shoe. Returns BleakClient or None."""
        try:
            client = BleakClient(address)
            await client.connect()
            self._log("info", f"[{name}] Connected")
            return client
        except Exception as e:
            self._log("error", f"[{name}] Connection failed: {e}")
            return None
    
    async def _send_command(self, client, command, name):
        """Send BLE command to a shoe."""
        try:
            if client and client.is_connected:
                await client.write_gatt_char(
                    COMMAND_CHAR_UUID,
                    command.encode('utf-8'),
                    response=False
                )
                return True
        except Exception as e:
            self._log("error", f"[{name}] Send failed: {e}")
        return False
    
    async def _check_connected(self, client):
        """Check if a client is still connected."""
        try:
            return client is not None and client.is_connected
        except:
            return False
    
    async def _disconnect(self, client, name):
        """Disconnect a shoe."""
        try:
            if client:
                await client.disconnect()
                self._log("info", f"[{name}] Disconnected")
        except:
            pass
    
    async def _worker_async(self):
        """
        Single async worker managing both shoes.
        
        Loop:
        1. If either shoe disconnected -> scan for BOTH (one scan finds both)
        2. Process command queues for connected shoes
        3. Periodic status report every 30 seconds
        """
        self._log("info", "[DUAL_SHOE] Worker started (single event loop)")
        
        while self.running:
            try:
                # Check if connections are still alive
                if self.left_connected:
                    if not await self._check_connected(self.left_client):
                        self._log("warning", "[LEFT_SHOE] Connection lost")
                        self.left_connected = False
                        self.left_client = None
                        self.left_address = None
                
                if self.right_connected:
                    if not await self._check_connected(self.right_client):
                        self._log("warning", "[RIGHT_SHOE] Connection lost")
                        self.right_connected = False
                        self.right_client = None
                        self.right_address = None
                
                # Scan if either shoe needs connecting
                need_left = not self.left_connected
                need_right = not self.right_connected
                
                if need_left or need_right:
                    scanning = []
                    if need_left:
                        scanning.append("LEFT")
                    if need_right:
                        scanning.append("RIGHT")
                    self._log("info", f"[DUAL_SHOE] Scanning for: {', '.join(scanning)}...")
                    
                    left_addr, right_addr = await self._scan_for_shoes()
                    
                    # Connect left if found
                    if left_addr and not self.left_connected:
                        self.left_address = left_addr
                        self.left_client = await self._connect_shoe(left_addr, "LEFT_SHOE")
                        if self.left_client:
                            self.left_connected = True
                    
                    # Connect right if found
                    if right_addr and not self.right_connected:
                        self.right_address = right_addr
                        self.right_client = await self._connect_shoe(right_addr, "RIGHT_SHOE")
                        if self.right_client:
                            self.right_connected = True
                    
                    # If still missing shoes, wait before next scan
                    if not self.left_connected or not self.right_connected:
                        await asyncio.sleep(RECONNECT_DELAY)
                        continue
                
                # Process command queues
                left_cmd = None
                right_cmd = None
                with self.lock:
                    if self.left_queue:
                        left_cmd = self.left_queue.pop(0)
                    if self.right_queue:
                        right_cmd = self.right_queue.pop(0)
                
                if left_cmd and self.left_connected:
                    ok = await self._send_command(self.left_client, left_cmd, "LEFT_SHOE")
                    if not ok:
                        self.left_connected = False
                        self.left_client = None
                        self.left_address = None
                
                if right_cmd and self.right_connected:
                    ok = await self._send_command(self.right_client, right_cmd, "RIGHT_SHOE")
                    if not ok:
                        self.right_connected = False
                        self.right_client = None
                        self.right_address = None
                
                # Periodic status report
                now = time.time()
                if now - self.last_status_time >= STATUS_CHECK_INTERVAL:
                    self.last_status_time = now
                    left_ok = self.left_connected
                    right_ok = self.right_connected
                    if left_ok and right_ok:
                        self._log("info", "[DUAL_SHOE] Both shoes connected")
                    else:
                        missing = []
                        if not left_ok:
                            missing.append("LEFT")
                        if not right_ok:
                            missing.append("RIGHT")
                        self._log("warning",
                            f"[DUAL_SHOE] {', '.join(missing)} shoe(s) not connected - still scanning")
                
                await asyncio.sleep(0.1)
                
            except Exception as e:
                self._log("error", f"[DUAL_SHOE] Worker error: {e}")
                await asyncio.sleep(1.0)
        
        # Cleanup
        await self._disconnect(self.left_client, "LEFT_SHOE")
        await self._disconnect(self.right_client, "RIGHT_SHOE")
        self._log("info", "[DUAL_SHOE] Worker stopped")
    
    def _worker_loop(self):
        """Thread entry point: runs the single async event loop."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(self._worker_async())
        loop.close()
    
    def start(self):
        """Start the dual shoe controller."""
        self._log("info", "[DUAL_SHOE] Starting BLE worker for both shoes...")
        self.running = True
        self.last_status_time = time.time()
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()
    
    def stop(self):
        """Stop the dual shoe controller."""
        self.running = False
        if self.worker_thread:
            self.worker_thread.join(timeout=5.0)
    
    def send_haptic(self, direction):
        """
        Send haptic feedback command.
        
        Args:
            direction: "LEFT" or "RIGHT"
        """
        with self.lock:
            if direction == "LEFT":
                if "LEFT" not in self.left_queue:
                    if len(self.left_queue) >= MAX_QUEUE_SIZE:
                        self.left_queue.pop(0)
                    self.left_queue.append("LEFT")
            elif direction == "RIGHT":
                if "RIGHT" not in self.right_queue:
                    if len(self.right_queue) >= MAX_QUEUE_SIZE:
                        self.right_queue.pop(0)
                    self.right_queue.append("RIGHT")
    
    def is_connected(self, shoe="both"):
        """Check if shoes are connected."""
        if shoe == "left":
            return self.left_connected
        elif shoe == "right":
            return self.right_connected
        else:
            return self.left_connected and self.right_connected
