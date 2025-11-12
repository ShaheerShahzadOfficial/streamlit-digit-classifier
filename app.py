import streamlit as st
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Handwritten Digit Classifier",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -------------------------------
# Custom CSS for better UI
# -------------------------------
st.markdown("""
    <style>
    /* Main background gradient */
    .stApp {
        background: linear-gradient(135deg, #4b6cb7 0%, #182848 100%);
    }
    
    /* Custom container styling */
    .main-container {
        background: rgba(255, 255, 255, 0.95);
        padding: 2rem;
        border-radius: 20px;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
        backdrop-filter: blur(4px);
        border: 1px solid rgba(255, 255, 255, 0.18);
    }
    
    /* Title styling */
    .title-text {
      
        font-size: 3.5rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.5rem;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    .subtitle-text {
        text-align: center;
        color: #000;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    
    /* Card styling */
    .result-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        margin: 1rem 0;
    }
    
    .prediction-digit {
        font-size: 4rem;
        font-weight: bold;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .confidence-text {
        font-size: 1.5rem;
        margin-top: 0.5rem;
        opacity: 0.9;
    }
    
    /* Image container styling */
    .image-container {
        background: white;
        padding: 1rem;
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        text-align: center;
    }
    
    /* Subheader styling */
    .stApp h3 {
        color: #667eea;
        font-weight: 600;
    }
    
    /* File uploader styling */
    .stFileUploader {
        background: #25262f;
        opacity: 1;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }
    .stFileUploader > label {
            font-weight: 600;
        color: #764ba2;
    }
            
    /* Info box styling */
    .stAlert {
        background: #fff;
        border-radius: 15px;
        border-left: 6px solid #667eea;
    }
    </style>
""", unsafe_allow_html=True)

# -------------------------------
# Load the trained model
# -------------------------------
@st.cache_resource
def load_digit_model():
    try:
        trained_model = load_model('image_classifier.h5')
        return trained_model
    except Exception as e:
        st.error("❌ Model file 'digit_model.h5' not found! Please place it in the same folder as app.py.")
        st.stop()

classifier_model = load_digit_model()

# -------------------------------
# Header Section
# -------------------------------
st.markdown('<h1 class="title-text">🔢 Handwritten Digit Classifier</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle-text">✨ Upload a handwritten digit image (0–9) and watch AI predict it with confidence! ✨</p>', unsafe_allow_html=True)

st.markdown("---")

# -------------------------------
# Image preprocessing function
# -------------------------------
def preprocess_image(input_image, network_type='cnn'):
    # Convert to grayscale and resize
    grayscale_img = input_image.convert('L').resize((28, 28))
    normalized_array = np.array(grayscale_img) / 255.0

    # Invert colors if needed
    if np.mean(normalized_array) > 0.5:
        normalized_array = 1 - normalized_array

    # Reshape according to model type
    if network_type == 'cnn':
        reshaped_input = normalized_array.reshape(1, 28, 28, 1)
    else:  # dense model
        reshaped_input = normalized_array.reshape(1, 784)
    
    return grayscale_img, reshaped_input

# -------------------------------
# File Upload Section
# -------------------------------
col_left, col_center, col_right = st.columns([1, 2, 1])
with col_center:
    user_upload = st.file_uploader(
        "Drop your image here or click to browse",
        type=["png", "jpg", "jpeg"],
        help="Upload a clear image of a handwritten digit (0-9)",
    )

if user_upload:
    st.markdown("---")
    
    # Open image
    original_image = Image.open(user_upload)

    # Detect model type automatically
    network_architecture = 'cnn' if len(classifier_model.input_shape) == 4 else 'dense'

    # Preprocess
    processed_grayscale, model_input_array = preprocess_image(original_image, network_architecture)

    # Prediction
    prediction_results = classifier_model.predict(model_input_array)
    final_prediction = np.argmax(prediction_results)
    prediction_confidence = np.max(prediction_results) * 100

    # -------------------------------
    # Results Display Section
    # -------------------------------
    
    # Top Section: Images
    st.markdown("### 🖼️ Image Analysis")
    img_col1, img_col2, img_col3 = st.columns([1, 1, 1])
    
    with img_col1:
        st.markdown("#### � Original Upload")
        st.image(original_image, use_container_width=True)
    
    with img_col2:
        st.markdown("#### � Preprocessed (28×28)")
        st.image(processed_grayscale, use_container_width=True)
    
    with img_col3:
        st.markdown("#### 🎯 Prediction Result")
        st.markdown(f"""
            <div class="result-card">
                <p class="prediction-digit">{final_prediction}</p>
                <p class="confidence-text">Confidence: {prediction_confidence:.2f}%</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Bottom Section: Probability Distribution
    st.markdown("### 📊 Probability Distribution Across All Digits")
    
    # Create enhanced probability chart
    prob_figure, prob_axes = plt.subplots(figsize=(12, 4))
    
    # Create gradient colors
    colors = ['#667eea' if i == final_prediction else '#e0e7ff' for i in range(10)]
    bars = prob_axes.bar(range(10), prediction_results[0], color=colors, edgecolor='#667eea', linewidth=2)
    
    # Highlight the predicted digit
    bars[final_prediction].set_color('#764ba2')
    
    # Styling the chart
    prob_axes.set_xticks(range(10))
    prob_axes.set_xticklabels([str(i) for i in range(10)], fontsize=14, fontweight='bold')
    prob_axes.set_xlabel("Digit Classes", fontsize=14, fontweight='bold', color='#667eea')
    prob_axes.set_ylabel("Confidence Probability", fontsize=14, fontweight='bold', color='#667eea')
    prob_axes.set_ylim(0, 1.0)
    prob_axes.grid(axis='y', alpha=0.3, linestyle='--')
    prob_axes.set_facecolor('#f8f9fa')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, prediction_results[0])):
        height = bar.get_height()
        if val > 0.01:  # Only show labels for significant values
            prob_axes.text(bar.get_x() + bar.get_width()/2., height,
                          f'{val:.2%}',
                          ha='center', va='bottom', fontsize=10, fontweight='bold',
                          color='#667eea' if i == final_prediction else '#666')
    
    plt.tight_layout()
    st.pyplot(prob_figure, use_container_width=True)
    
    # Add interpretation
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("🎯 Predicted Digit", final_prediction, delta=None)
    
    with col2:
        st.metric("💪 Confidence Level", f"{prediction_confidence:.2f}%", delta=None)
    
    with col3:
        second_best = np.argsort(prediction_results[0])[-2]
        second_conf = prediction_results[0][second_best] * 100
        st.metric("🥈 Second Choice", f"{second_best} ({second_conf:.1f}%)", delta=None)

else:
    # Welcome message with instructions
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.info("👆 **Upload an image above to get started!**")
        st.markdown("""
            <div style='background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 4px 15px rgba(0,0,0,0.1); margin-top: 2rem;'>
                <h3 style='color: #667eea; text-align: center;'>📝 How to Use</h3>
                <ol style='line-height: 2; color: #555;'>
                    <li><b>Prepare your image:</b> Draw or find a clear handwritten digit (0-9)</li>
                    <li><b>Upload:</b> Click the upload button above and select your image</li>
                    <li><b>Analyze:</b> Watch as AI predicts your digit instantly!</li>
                    <li><b>Explore:</b> Check the confidence levels and probability distribution</li>
                </ol>
                <p style='text-align: center; color: #764ba2; margin-top: 1rem;'><b>💡 Tip:</b> Clear, centered digits work best!</p>
            </div>
        """, unsafe_allow_html=True)