"""
Startup script to run both backend and frontend services
"""
import subprocess
import sys
import time
import os

def start_backend():
    """Start the FastAPI backend server"""
    print(" Starting Backend Server on http://localhost:8000")
    # Use stdout=None to inherit stdout/stderr and prevent pipe buffer deadlock
    backend_process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.backend.app:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
    )
    return backend_process

def start_frontend():
    """Start the Streamlit frontend"""
    print(" Starting Frontend Server on http://localhost:8501")
    frontend_process = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "src/frontend/app.py", "--server.port", "8501"]
    )
    return frontend_process

def main():
    print("=" * 60)
    print(" Hyperspectral Anomaly Detection System - Full Stack Launcher")
    print("=" * 60)
    
    os.makedirs("data/user_uploads", exist_ok=True)
    
    backend = None
    frontend = None
    try:
        backend = start_backend()
        time.sleep(3)
        
        frontend = start_frontend()
        time.sleep(2)
        
        print("\n" + "=" * 60)
        print(" Both services are running!")
        print("=" * 60)
        print(" Backend API:  http://localhost:8000")
        print(" Frontend UI:  http://localhost:8501")
        print("=" * 60)
        print("\nPress Ctrl+C to stop both services\n")
        
        while True:
            time.sleep(1)
            if backend.poll() is not None:
                print("  Backend stopped unexpectedly")
                break
            if frontend.poll() is not None:
                print("  Frontend stopped unexpectedly")
                break
                
    except KeyboardInterrupt:
        print("\n\n Shutting down services...")
    except Exception as e:
        print(f" Error: {e}")
        sys.exit(1)
    finally:
        for proc in (backend, frontend):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        print(" Services stopped successfully")

if __name__ == "__main__":
    main()
