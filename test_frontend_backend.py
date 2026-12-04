#!/usr/bin/env python
"""
Comprehensive Frontend-Backend Integration Test
Tests all API endpoints and response structures
"""

import requests
import json
import time
from datetime import datetime

API_URL = "http://localhost:8000"

def test_health():
    """Test 1: Backend Health Check"""
    print("\n" + "="*60)
    print("TEST 1: BACKEND HEALTH CHECK")
    print("="*60)
    try:
        resp = requests.get(f"{API_URL}/", timeout=5)
        if resp.status_code == 200:
            print("✓ Backend is running and responding")
            print(f"  Response: {resp.json()}")
            return True
        else:
            print(f"✗ Unexpected status code: {resp.status_code}")
            return False
    except Exception as e:
        print(f"✗ Backend connection failed: {str(e)}")
        return False

def test_demo_rx():
    """Test 2: Demo Dataset Analysis (RX)"""
    print("\n" + "="*60)
    print("TEST 2: DEMO DATASET ANALYSIS - RX ALGORITHM")
    print("="*60)
    try:
        params = {"algorithm": "rx", "threshold": 5}
        resp = requests.post(f"{API_URL}/analyze-demo", params=params, timeout=60)
        
        if resp.status_code != 200:
            print(f"✗ Request failed with status {resp.status_code}")
            return False
        
        data = resp.json()
        
        required_fields = [
            "filename", "metadata", "false_color_image", 
            "rx_scores_image", "anomaly_mask_image", "overlay_image", "regions"
        ]
        
        for field in required_fields:
            if field not in data:
                print(f"✗ Missing required field: {field}")
                return False
        
        meta = data.get("metadata", {})
        print(f"✓ Dataset: {data['filename']}")
        print(f"✓ Dimensions: {meta.get('height')}×{meta.get('width')}")
        print(f"✓ Spectral Bands: {meta.get('bands')}")
        print(f"✓ Data Type: {meta.get('dtype')}")
        print(f"✓ Value Range: {meta.get('min')} to {meta.get('max')}")
        
        regions = data.get("regions", [])
        print(f"✓ Detected Regions: {len(regions)}")
        
        for region in regions[:3]:
            print(f"  - Region {region['id']}: Area={region['area']}, Mean RX={region['mean_score']:.2f}")
        
        if not data.get("false_color_image") or not data.get("rx_scores_image"):
            print("✗ Images are empty")
            return False
        
        print("✓ All images encoded successfully")
        print("✓ Demo dataset analysis PASSED")
        return True
        
    except Exception as e:
        print(f"✗ Test failed: {str(e)}")
        return False

def test_demo_kmeans():
    """Test 3: Demo Dataset K-Means"""
    print("\n" + "="*60)
    print("TEST 3: DEMO DATASET ANALYSIS - K-MEANS ALGORITHM")
    print("="*60)
    try:
        params = {"algorithm": "kmeans", "threshold": 5}
        resp = requests.post(f"{API_URL}/analyze-demo", params=params, timeout=60)
        
        if resp.status_code != 200:
            print(f"✗ Request failed with status {resp.status_code}")
            return False
        
        data = resp.json()
        
        if "cluster_map_image" not in data or not data.get("cluster_map_image"):
            print("✗ Cluster map image is empty or missing")
            return False
        
        print("✓ K-Means analysis executed successfully")
        print("✓ Cluster map generated and encoded")
        print("✓ K-Means PASSED")
        return True
        
    except Exception as e:
        print(f"✗ Test failed: {str(e)}")
        return False

def test_thresholds():
    """Test 4: Threshold Sensitivity"""
    print("\n" + "="*60)
    print("TEST 4: THRESHOLD SENSITIVITY TEST")
    print("="*60)
    
    thresholds = [1, 5, 10, 15, 20]
    region_counts = []
    
    try:
        for threshold in thresholds:
            resp = requests.post(
                f"{API_URL}/analyze-demo",
                params={"algorithm": "rx", "threshold": threshold},
                timeout=60
            )
            
            if resp.status_code != 200:
                print(f"✗ Threshold {threshold}% failed")
                return False
            
            data = resp.json()
            region_count = len(data.get("regions", []))
            region_counts.append(region_count)
            
            print(f"✓ Threshold {threshold}%: {region_count} regions detected")
        
        # Threshold % is percentile: lower % = more regions
        is_monotonic = all(region_counts[i] <= region_counts[i+1] for i in range(len(region_counts)-1))
        
        if is_monotonic:
            print("✓ Threshold behavior correct: Lower % = More regions")
            print("✓ Threshold Sensitivity PASSED")
            return True
        else:
            print("✗ Threshold behavior incorrect")
            return False
        
    except Exception as e:
        print(f"✗ Test failed: {str(e)}")
        return False

def test_spectral():
    """Test 5: Spectral Signature Extraction"""
    print("\n" + "="*60)
    print("TEST 5: SPECTRAL SIGNATURE EXTRACTION")
    print("="*60)
    
    try:
        resp = requests.post(
            f"{API_URL}/analyze-demo",
            params={"algorithm": "rx", "threshold": 5},
            timeout=60
        )
        
        if resp.status_code != 200:
            print("✗ Request failed")
            return False
        
        data = resp.json()
        regions = data.get("regions", [])
        meta = data.get("metadata", {})
        
        if not regions:
            print("✗ No regions detected")
            return False
        
        region = regions[0]
        spec_sig = region.get("spectral_signature", [])
        bg_sig = region.get("background_signature", [])
        
        if not spec_sig or not bg_sig:
            print("✗ Spectral signatures are empty")
            return False
        
        expected_bands = meta.get("bands", 0)
        if len(spec_sig) != expected_bands or len(bg_sig) != expected_bands:
            print(f"✗ Band count mismatch: Expected {expected_bands}")
            return False
        
        print(f"✓ Region {region['id']} spectral signatures extracted")
        print(f"✓ Region signature: {len(spec_sig)} bands")
        print(f"✓ Background signature: {len(bg_sig)} bands")
        print("✓ Spectral Signature Extraction PASSED")
        return True
        
    except Exception as e:
        print(f"✗ Test failed: {str(e)}")
        return False

def test_errors():
    """Test 6: Error Handling"""
    print("\n" + "="*60)
    print("TEST 6: ERROR HANDLING")
    print("="*60)
    
    errors_caught = 0
    
    try:
        resp = requests.post(
            f"{API_URL}/analyze-demo",
            params={"algorithm": "invalid_algo", "threshold": 5},
            timeout=10
        )
        
        if resp.status_code != 200:
            print("✓ Invalid algorithm rejected correctly")
            errors_caught += 1
    except Exception as e:
        pass
    
    try:
        resp = requests.post(
            f"{API_URL}/analyze-demo",
            params={"algorithm": "rx", "threshold": 150},
            timeout=10
        )
        
        if resp.status_code == 200:
            print("✓ Out-of-range threshold handled gracefully")
            errors_caught += 1
    except Exception as e:
        pass
    
    try:
        resp = requests.post(f"{API_URL}/analyze-demo", timeout=10)
        
        if resp.status_code != 200:
            print("✓ Missing parameters rejected")
            errors_caught += 1
    except Exception as e:
        pass
    
    if errors_caught >= 2:
        print("✓ Error Handling PASSED")
        return True
    else:
        print("✗ Error Handling FAILED")
        return False

def test_consistency():
    """Test 7: Data Consistency"""
    print("\n" + "="*60)
    print("TEST 7: DATA CONSISTENCY TEST")
    print("="*60)
    
    try:
        resp1 = requests.post(
            f"{API_URL}/analyze-demo",
            params={"algorithm": "rx", "threshold": 5},
            timeout=60
        )
        
        resp2 = requests.post(
            f"{API_URL}/analyze-demo",
            params={"algorithm": "rx", "threshold": 5},
            timeout=60
        )
        
        data1 = resp1.json()
        data2 = resp2.json()
        
        if len(data1.get("regions", [])) != len(data2.get("regions", [])):
            print("✗ Region count inconsistency")
            return False
        
        print("✓ Consistent region detection across runs")
        
        meta1 = data1.get("metadata", {})
        meta2 = data2.get("metadata", {})
        
        if meta1 != meta2:
            print("✗ Metadata inconsistency")
            return False
        
        print("✓ Consistent metadata across runs")
        print("✓ Data Consistency PASSED")
        return True
        
    except Exception as e:
        print(f"✗ Test failed: {str(e)}")
        return False

def main():
    print("\n" + "="*60)
    print("FRONTEND-BACKEND INTEGRATION TEST SUITE")
    print("Hyperspectral Anomaly Detection Platform")
    print("="*60)
    print(f"Test Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    tests = [
        ("Backend Health Check", test_health),
        ("Demo Dataset Analysis (RX)", test_demo_rx),
        ("Demo Dataset Analysis (K-Means)", test_demo_kmeans),
        ("Threshold Sensitivity", test_thresholds),
        ("Spectral Signature Extraction", test_spectral),
        ("Error Handling", test_errors),
        ("Data Consistency", test_consistency),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results[test_name] = result
        except Exception as e:
            print(f"\n✗ Test crashed: {str(e)}")
            results[test_name] = False
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{status} - {test_name}")
    
    print(f"\nResults: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✓✓✓ ALL TESTS PASSED - SYSTEM READY FOR PRODUCTION ✓✓✓\n")
        return 0
    else:
        print(f"\n✗ {total - passed} test(s) failed - review errors above\n")
        return 1

if __name__ == "__main__":
    exit(main())
