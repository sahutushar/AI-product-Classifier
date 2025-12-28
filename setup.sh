#!/bin/bash

echo "🚀 Setting up AI Product Classifier Pro..."

# Install dependencies
pip install -r requirements.txt

echo "✅ Dependencies installed!"

# Check if model exists
if [ ! -f "model/retail_model.h5" ]; then
    echo "⚠️  Model not found. Please train the model first:"
    echo "   python model/create_labels.py"
    echo "   python train.py"
else
    echo "✅ Model found!"
fi

echo "🎉 Setup complete! Run: streamlit run app.py"