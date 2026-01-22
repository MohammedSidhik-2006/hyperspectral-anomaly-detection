"""
Quick test script to verify backend-frontend connection
"""
import requests
import sys

def test_backend():
    """Test if backend is running and responding"""
    try:
        response = requests.get("http://localhost:8000/", timeout=5)
        if response.status_code == 200:
            print("✅ Backend is running!")
            print(f"   Response: {response.json()}")
            return True
        else:
            print(f"⚠️  Backend responded with status {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Backend is not running!")
        print("   Start it with: python run.py")
        return False
    except Exception as e:
        print(f"❌ Error connecting to backend: {e}")
        return False

def test_frontend():
    """Test if frontend is accessible"""
    try:
        response = requests.get("http://localhost:8501/", timeout=5)
        if response.status_code == 200:
            print("✅ Frontend is running!")
            return True
        else:
            print(f"⚠️  Frontend responded with status {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Frontend is not running!")
        print("   Start it with: streamlit run src/frontend/app.py")
        return False
    except Exception as e:
        print(f"❌ Error connecting to frontend: {e}")
        return False

def main():
    print("=" * 60)
    print("🔍 Testing Hyperspectral Anomaly Detection System Connection")
    print("=" * 60)
    print()
    
    backend_ok = test_backend()
    print()
    frontend_ok = test_frontend()
    print()
    print("=" * 60)
    
    if backend_ok and frontend_ok:
        print("✅ All systems operational!")
        print("🌐 Open http://localhost:8501 to use the application")
        sys.exit(0)
    else:
        print("⚠️  Some services are not running")
        print("💡 Run: python start_app.py")
        sys.exit(1)

if __name__ == "__main__":
    main()
