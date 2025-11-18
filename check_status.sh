#!/bin/bash

echo "🔍 FairFace Training Status Check"
echo "================================="
echo ""

# Check if training process is running
if pgrep -f "python train_model.py" > /dev/null; then
    echo "✅ Training is RUNNING"
    echo "Process ID: $(pgrep -f 'python train_model.py')"
else
    echo "❌ Training is NOT running"
fi

echo ""

# Check for output files
echo "📁 Output Files:"
if [ -f "trained_model.pth" ]; then
    echo "  ✅ trained_model.pth ($(ls -lh trained_model.pth | awk '{print $5}'))"
else
    echo "  ⏳ trained_model.pth (not created yet)"
fi

if [ -f "training_results.json" ]; then
    echo "  ✅ training_results.json ($(ls -lh training_results.json | awk '{print $5}'))"
else
    echo "  ⏳ training_results.json (not created yet)"
fi

if [ -f "training_history.png" ]; then
    echo "  ✅ training_history.png ($(ls -lh training_history.png | awk '{print $5}'))"
else
    echo "  ⏳ training_history.png (not created yet)"
fi

if [ -f "confusion_matrix.png" ]; then
    echo "  ✅ confusion_matrix.png ($(ls -lh confusion_matrix.png | awk '{print $5}'))"
else
    echo "  ⏳ confusion_matrix.png (not created yet)"
fi

echo ""

# Check system resources
echo "💻 System Resources:"
echo "  CPU Usage: $(top -l 1 | grep "CPU usage" | awk '{print $3}')"
echo "  Memory: $(top -l 1 | grep "PhysMem" | awk '{print $2}')"

echo ""
echo "⏰ $(date)"


