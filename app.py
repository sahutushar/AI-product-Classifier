import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime

# Set random seeds for reproducibility
tf.keras.utils.set_random_seed(42)
tf.config.experimental.enable_op_determinism()

# Page configuration
st.set_page_config(
    page_title="AI Product Classifier",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional CSS styling
st.markdown("""
<style>
    .main {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    .header-section {
        background: linear-gradient(135deg, #2c3e50, #3498db);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 8px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        border-left: 4px solid #3498db;
        margin: 1rem 0;
        color: #2c3e50;
    }
    
    .metric-card h3 {
        color: #2c3e50;
        margin-bottom: 0.5rem;
    }
    
    .metric-card h2 {
        color: #3498db;
        margin: 0;
    }
    
    .upload-area {
        border: 2px dashed #3498db;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        background: #f8f9fa;
        margin: 1rem 0;
    }
    
    .result-box {
        background: white;
        padding: 1.5rem;
        border-radius: 8px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
    
    .confidence-high {
        background: #d4edda;
        border-left: 4px solid #28a745;
        color: #155724;
    }
    
    .confidence-medium {
        background: #fff3cd;
        border-left: 4px solid #ffc107;
        color: #856404;
    }
    
    .confidence-low {
        background: #f8d7da;
        border-left: 4px solid #dc3545;
        color: #721c24;
    }
</style>
""", unsafe_allow_html=True)

# Load model and labels
@st.cache_resource
def load_model():
    try:
        return tf.keras.models.load_model("model/retail_model.h5")
    except (FileNotFoundError, OSError):
        st.error("Model file not found. Please train the model first.")
        st.stop()

@st.cache_data
def load_labels():
    try:
        with open("model/labels.json", "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        st.error("Labels file not found or corrupted.")
        st.stop()

model = load_model()
class_names = load_labels()

# Header
st.markdown("""
<div class="header-section">
    <h1>AI Product Classifier</h1>
    <p>Machine Learning-based Product Recognition System</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### Model Information")
    st.markdown(f"""
    - **Architecture**: MobileNetV2
    - **Categories**: {len(class_names)}
    - **Input Size**: 224x224x3
    - **Framework**: TensorFlow
    """)
    
    st.markdown("### Supported Categories")
    for category in class_names[:10]:
        st.markdown(f"• {category}")
    if len(class_names) > 10:
        st.markdown(f"• ... and {len(class_names)-10} more")

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### Upload Image")
    st.markdown('<div class="upload-area">', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Choose a product image",
        type=["jpg", "jpeg", "png"],
        help="Upload a clear image of the product"
    )
    st.markdown('</div>', unsafe_allow_html=True)
    
    if uploaded_file:
        st.markdown("**File Details:**")
        st.markdown(f"- Name: {uploaded_file.name}")
        st.markdown(f"- Size: {uploaded_file.size / 1024:.1f} KB")
        st.markdown(f"- Type: {uploaded_file.type}")

with col2:
    st.markdown("### Image Preview")
    if uploaded_file:
        with Image.open(uploaded_file) as image:
            image = image.convert("RGB")
            st.image(image, caption="Uploaded Image", use_column_width=True)
    else:
        st.info("Upload an image to see preview")

# Analysis section
if uploaded_file:
    st.markdown("---")
    st.markdown("### Analysis Results")
    
    with st.spinner("Analyzing image..."):
        with Image.open(uploaded_file) as image:
            image = image.convert("RGB")
            img = image.resize((224, 224))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            prediction = model.predict(img_array, verbose=0)
            probabilities = prediction[0]
            
            # Get top 3 predictions
            top_indices = np.argsort(probabilities)[::-1][:3]
            top_confidence = probabilities[top_indices[0]] * 100
            top_label = class_names[top_indices[0]]
    
    # Results display
    col1, col2, col3 = st.columns(3)
    
    with col1:
        confidence_class = "high" if top_confidence >= 70 else "medium" if top_confidence >= 40 else "low"
        st.markdown(f"""
        <div class="metric-card confidence-{confidence_class}">
            <h3>Confidence</h3>
            <h2>{top_confidence:.1f}%</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Predicted Product</h3>
            <h2>{top_label.title()}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        processing_time = datetime.now().strftime('%H:%M:%S')
        st.markdown(f"""
        <div class="metric-card">
            <h3>Analysis Time</h3>
            <h2>{processing_time}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    # Detailed results
    st.markdown("### Prediction Breakdown")
    
    # Create chart
    chart_data = pd.DataFrame({
        'Product': [class_names[i].title() for i in top_indices],
        'Confidence': [probabilities[i] * 100 for i in top_indices]
    })
    
    fig = px.bar(
        chart_data, 
        x='Confidence', 
        y='Product',
        orientation='h',
        title="Top 3 Predictions"
    )
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)
    
    # Final result
    if top_confidence >= 70:
        result_class = "high"
        result_message = f"Product identified as {top_label.title()} with high confidence ({top_confidence:.1f}%)"
    elif top_confidence >= 40:
        result_class = "medium"
        result_message = f"Possible match: {top_label.title()} with moderate confidence ({top_confidence:.1f}%)"
    else:
        result_class = "low"
        result_message = "Product not recognized with sufficient confidence. Please try a clearer image."
    
    st.markdown(f"""
    <div class="result-box confidence-{result_class}">
        <h3>Final Result</h3>
        <p>{result_message}</p>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <p>AI Product Classifier | Built with TensorFlow and Streamlit</p>
</div>
""", unsafe_allow_html=True)