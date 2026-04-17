#!/usr/bin/env python
"""
run_api.py
----------
Start the FastAPI hospital patient forecasting server.

Usage:
    python run_api.py [--host HOST] [--port PORT] [--reload]

Example:
    python run_api.py                          # Default: localhost:8000
    python run_api.py --host 0.0.0.0 --port 9000
    python run_api.py --reload                 # Auto-reload on code changes
"""

import sys
import os
import argparse
import subprocess


def main():
    parser = argparse.ArgumentParser(
        description="Run the hospital forecast API server"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Auto-reload on code changes")
    
    args = parser.parse_args()
    
    cmd = [
        sys.executable, "-m", "uvicorn",
        "api.main:app",
        f"--host={args.host}",
        f"--port={args.port}",
    ]
    
    if args.reload:
        cmd.append("--reload")
    
    print(f"\n🏥 Starting Hospital Forecast API...")
    print(f"   Host: {args.host}")
    print(f"   Port: {args.port}")
    print(f"   Reload: {'Yes' if args.reload else 'No'}")
    print(f"\n📚 API Documentation: http://{args.host}:{args.port}/docs")
    print(f"📚 ReDoc: http://{args.host}:{args.port}/redoc\n")
    
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n\n✋ Server stopped.")
        return 0
    except FileNotFoundError:
        print("\n❌ Error: uvicorn not found. Please install it: pip install uvicorn")
        return 1
    except Exception as e:
        print(f"\n❌ Error starting server: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
