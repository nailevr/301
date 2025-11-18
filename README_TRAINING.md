# FairFace Training on Mac M4 Pro

This directory contains everything needed to train a race classification model using the FairFace dataset on your Mac M4 Pro.

## 🚀 Quick Start

### 1. Setup Environment
```bash
# Run the setup script
./setup_training.sh

# Activate the virtual environment
source fairface_env/bin/activate
```

### 2. Start Training
```bash
python train_model.py
```

### 3. Test Inference
```bash
python inference.py
```

## 📁 Files Overview

- **`train_model.py`** - Main training script
- **`inference.py`** - Inference script for predictions
- **`requirements.txt`** - Python dependencies
- **`setup_training.sh`** - Environment setup script
- **`trained_model.pth`** - Trained model (created after training)
- **`training_results.json`** - Training metrics and results

## ⚙️ Configuration

The training configuration is in `train_model.py`:

```python
CONFIG = {
    'batch_size': 32,           # Adjust based on your M4 Pro memory
    'learning_rate': 0.001,     # Learning rate
    'num_epochs': 20,           # Number of training epochs
    'image_size': 224,          # Input image size
    'num_classes': 7,           # Number of race classes
    'race_labels': ['East Asian', 'Indian', 'Black', 'White', 
                    'Middle Eastern', 'Latino_Hispanic', 'Southeast Asian']
}
```

## 🎯 Model Architecture

- **Backbone**: ResNet18 (pre-trained on ImageNet)
- **Optimizer**: Adam
- **Loss Function**: CrossEntropyLoss
- **Data Augmentation**: Random horizontal flip, rotation, color jitter
- **Device**: MPS (Metal Performance Shaders) for M4 Pro

## 📊 Expected Performance

On Mac M4 Pro:
- **Training Time**: 2-6 hours (depending on epochs)
- **Memory Usage**: ~8-12GB
- **Expected Accuracy**: 70-85% (varies by dataset)

## 🔧 Customization

### Adjust Batch Size
If you get memory errors, reduce `batch_size` in CONFIG:
```python
'batch_size': 16  # or 8 for lower memory usage
```

### Change Number of Epochs
```python
'num_epochs': 30  # for longer training
```

### Modify Learning Rate
```python
'learning_rate': 0.0005  # for slower learning
```

## 📈 Monitoring Training

The script will generate:
- **Training plots**: `training_history.png`
- **Confusion matrix**: `confusion_matrix.png`
- **Results JSON**: `training_results.json`

## 🚨 Important Notes

### Ethical Considerations
- This model is for **research purposes only**
- Be aware of **bias limitations** in racial classification
- Use **responsibly** and with proper disclaimers
- Consider **privacy implications** when using

### Technical Limitations
- **Accuracy varies** by image quality and lighting
- **Bias exists** in training data and model
- **Not suitable** for high-stakes decisions
- **Use with caution** in production environments

## 🔄 Integration with Web App

After training, you can integrate the model with your web app:

1. **Load the trained model** in your web app
2. **Use the inference script** for predictions
3. **Add proper disclaimers** about model limitations
4. **Implement face detection** for group images

## 🆘 Troubleshooting

### Memory Issues
- Reduce batch size
- Close other applications
- Use gradient checkpointing

### Slow Training
- Ensure MPS is being used (check device output)
- Increase batch size if memory allows
- Use mixed precision training

### Model Not Loading
- Check file paths
- Ensure model was saved correctly
- Verify PyTorch version compatibility

## 📚 Next Steps

1. **Train the model** with your desired configuration
2. **Evaluate performance** using the generated metrics
3. **Integrate with web app** using the inference script
4. **Add face detection** for better group analysis
5. **Implement proper error handling** and user disclaimers

Happy training! 🎉


