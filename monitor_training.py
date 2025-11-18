#!/usr/bin/env python3
"""
Monitor training progress
"""

import os
import time
import json
from datetime import datetime

def monitor_training():
    """Monitor training progress"""
    print("🔍 Monitoring FairFace Training Progress...")
    print("=" * 50)
    
    while True:
        # Check if training is still running
        import subprocess
        result = subprocess.run(['ps', 'aux'], capture_output=True, text=True)
        training_running = 'python train_model.py' in result.stdout
        
        if not training_running:
            print("✅ Training completed!")
            break
        
        # Check for output files
        files_to_check = [
            'trained_model.pth',
            'training_results.json',
            'training_history.png',
            'confusion_matrix.png'
        ]
        
        print(f"\n⏰ {datetime.now().strftime('%H:%M:%S')} - Training in progress...")
        
        for file in files_to_check:
            if os.path.exists(file):
                size = os.path.getsize(file)
                print(f"📁 {file}: {size:,} bytes")
            else:
                print(f"⏳ {file}: Not created yet")
        
        # Check for any error logs
        if os.path.exists('training_error.log'):
            print("❌ Error log found!")
            with open('training_error.log', 'r') as f:
                print(f.read())
            break
        
        print("-" * 30)
        time.sleep(30)  # Check every 30 seconds

if __name__ == "__main__":
    monitor_training()


