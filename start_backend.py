"""
🏥 MediScan AI - Combined Backend Launcher
Starts both U-Net API and Professional Dashboard
"""

import subprocess
import threading
import time
import sys


def run_dashboard():
    """Run the professional dashboard"""
    print("🚀 Starting Professional Dashboard...")
    subprocess.run([sys.executable, "backend_dashboard.py"])


def run_unet_api():
    """Run the U-Net API"""
    print("🤖 Starting U-Net API...")
    subprocess.run([sys.executable, "backend_dashboard.py"])


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🏥 MediScan AI - Complete Backend System")
    print("=" * 60)
    print("\nStarting both services...")
    print("1. Professional Dashboard (Port 8001)")
    print("2. U-Net API (Port 8002)")
    print("\nAccess URLs:")
    print("• Dashboard: http://localhost:8001")
    print("• API Docs: http://localhost:8001/api/docs")
    print("• U-Net API: http://localhost:8002")
    print("=" * 60)

    # Run dashboard in main thread
    run_dashboard()