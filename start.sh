#!/bin/bash
# =========================================================================
# VISION Navigation System v6.4 — FINAL PRODUCTION
# All Expert Recommendations + Test Bug Fixes
# =========================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================"
echo " VISION Navigation System v6.4.2"
echo " FINAL + RIGHT SHOE HAPTIC FEEDBACK"
echo "============================================"
echo ""

# Kill stale processes
STALE_PIDS=$(pgrep -f "navigation_system.py" 2>/dev/null || true)
if [ -n "$STALE_PIDS" ]; then
    echo "[STARTUP] Cleaning up previous session..."
    kill -9 $STALE_PIDS 2>/dev/null || true
    sleep 1
fi

# Kill libcamera
pkill -9 -f libcamera 2>/dev/null || true
sleep 0.5

# Restart PipeWire
echo "[STARTUP] Preparing audio and camera systems..."
systemctl --user restart pipewire wireplumber 2>/dev/null || true
sleep 2

# Verify cameras
echo "[STARTUP] Verifying cameras..."
CAMERA_OK=$(python3 -c "
import sys, os
os.environ['LIBCAMERA_LOG_LEVELS'] = 'ERROR'
import logging
logging.getLogger('picamera2').setLevel(logging.ERROR)
from picamera2 import Picamera2
try:
    cam = Picamera2()
    info = cam.global_camera_info()
    cam.close()
    print(len(info))
    sys.exit(0)
except Exception:
    print(0)
    sys.exit(1)
" 2>/dev/null) || true

if [ "$CAMERA_OK" -gt 0 ] 2>/dev/null; then
    echo "[STARTUP] ✓ $CAMERA_OK cameras ready"
else
    echo "[STARTUP] ✗ Camera initialization failed. Attempting recovery..."
    pkill -9 -f python3 2>/dev/null || true
    pkill -9 -f libcamera 2>/dev/null || true
    systemctl --user restart pipewire wireplumber 2>/dev/null || true
    sleep 4
    
    CAMERA_OK=$(python3 -c "
import sys, os
os.environ['LIBCAMERA_LOG_LEVELS'] = 'ERROR'
import logging
logging.getLogger('picamera2').setLevel(logging.ERROR)
from picamera2 import Picamera2
try:
    cam = Picamera2()
    info = cam.global_camera_info()
    cam.close()
    print(len(info))
    sys.exit(0)
except Exception:
    print(0)
    sys.exit(1)
" 2>/dev/null) || true
    
    if [ "$CAMERA_OK" -gt 0 ] 2>/dev/null; then
        echo "[STARTUP] ✓ $CAMERA_OK cameras ready (after recovery)"
    else
        echo "[STARTUP] ✗ Critical: No cameras detected"
        echo "          Please reboot: sudo reboot"
        exit 1
    fi
fi

echo ""
echo "[STARTUP] All systems ready. Starting navigation..."
echo "[STARTUP] Logs will be saved to: logs/"
echo ""
echo "======================================"
echo " SAFETY REMINDER FOR OPERATORS:"
echo " - Stay within arm's reach of user"
echo " - Be ready to provide guidance"
echo " - Monitor system announcements"
echo " - Press Ctrl+C to stop anytime"
echo "======================================"
echo ""
echo "✅ ALL EXPERT RECOMMENDATIONS IMPLEMENTED:"
echo " ✓ Per-key speech gating (urgent warnings never suppressed)"
echo " ✓ TTS priority queue (STOP interrupts everything)"
echo " ✓ Runtime rear camera tracking"
echo " ✓ Safe UNKNOWN handling (warns about limited side view)"
echo " ✓ Preview camera config (faster, more stable)"
echo " ✓ 5-zone spatial positioning"
echo " ✓ Normalized risk weights"
echo " ✓ Comprehensive state logging"
echo " ✓ No post-shutdown speech"
echo " ✓ Freeze detection enabled after selftest"
echo ""
echo "🐛 TEST BUGS FIXED:"
echo " ✓ 'The obstacle' → Uses actual object name"
echo " ✓ No speech after Ctrl+C"
echo ""
echo "🚨 CRITICAL FIXES in v6.4.2:"
echo " ✓ Fixed command repetition (MIN_SPEECH_GAP = 3.0s)"
echo " ✓ Fixed object confusion (YOLO confidence raised to 0.45)"
echo " ✓ Reduced false 'path blocked' (thresholds raised 8-29%)"
echo " ✓ Less status spam (updates every 90s instead of 40s)"
echo " ✓ RIGHT SHOE haptic feedback (3 pulses on right turns)"
echo ""
echo "🐛 v6.4 FIXES (Maintained):"
echo " ✓ Spatial position bug fixed (no more 'on your right side' when ahead)"
echo " ✓ 2-3x faster reaction time (2-3s instead of 5-8s)"
echo " ✓ Faster camera switching (0.2s/0.1s instead of 0.5s/0.3s)"
echo " ✓ Reduced turn pauses (2.0s/1.5s instead of 3.0s/2.0s)"
echo ""
echo "CLI Options: $@"
echo ""

# Launch
exec env VISION_CLEAN_START=1 python3 navigation_system.py "$@"