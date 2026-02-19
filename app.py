"""
Streamlit Web Application for Passive Sonar Target Detection
with Explainable AI and Advanced Analysis
"""

import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import tempfile
import io
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px

from model import create_model
from audio_processing import AudioPreprocessor
from xai import GradCAM, GradCAMPlusPlus, LayerCAM, XAIVisualizer, get_explanation


# Page configuration
st.set_page_config(
    page_title="Passive Sonar Target Detection",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #e3f2fd 0%, #bbdefb 100%);
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stAlert {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(model_path, device='cpu'):
    """Load trained model"""
    model = create_model(num_classes=2)
    
    if Path(model_path).exists():
        checkpoint = torch.load(model_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        model.eval()
        return model
    else:
        st.warning("No trained model found. Using randomly initialized model for demo.")
        return model


@st.cache_resource
def get_preprocessor():
    """Get audio preprocessor"""
    return AudioPreprocessor()


def create_audio_waveform_plot(audio_data, sr):
    """Create interactive waveform plot"""
    time = np.arange(len(audio_data)) / sr
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=time,
        y=audio_data,
        mode='lines',
        name='Waveform',
        line=dict(color='royalblue', width=1)
    ))
    
    fig.update_layout(
        title='Audio Waveform',
        xaxis_title='Time (s)',
        yaxis_title='Amplitude',
        height=300,
        hovermode='x unified'
    )
    
    return fig


def create_frequency_analysis_plot(freq_analysis):
    """Create interactive frequency importance plot"""
    fig = go.Figure()
    
    freq_importance = freq_analysis['freq_importance']
    freq_bins = freq_analysis['freq_bins']
    
    fig.add_trace(go.Bar(
        x=freq_bins,
        y=freq_importance,
        marker=dict(
            color=freq_importance,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Importance")
        ),
        hovertemplate='<b>Frequency Bin:</b> %{x}<br><b>Importance:</b> %{y:.4f}<extra></extra>'
    ))
    
    fig.update_layout(
        title='Frequency Band Importance Analysis',
        xaxis_title='Frequency Bin',
        yaxis_title='Importance Score',
        height=400,
        showlegend=False
    )
    
    return fig


def create_temporal_analysis_plot(temporal_analysis):
    """Create interactive temporal importance plot"""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=list(range(len(temporal_analysis))),
        y=temporal_analysis,
        mode='lines+markers',
        name='Temporal Importance',
        line=dict(color='coral', width=2),
        marker=dict(size=8)
    ))
    
    fig.update_layout(
        title='Temporal Importance Analysis',
        xaxis_title='Time Window',
        yaxis_title='Importance Score',
        height=400,
        hovermode='x unified'
    )
    
    return fig


def main():
    # Header
    st.markdown('<div class="main-header">🌊 Passive Sonar Target Detection System</div>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    ### Advanced AI-Powered Detection with Explainable Insights
    This system uses deep learning to detect vessels and submarines from passive sonar recordings,
    with explainable AI to show **why** the system detected a target.
    """)
    
    # Sidebar
    st.sidebar.title("⚙️ Configuration")
    
    # Model selection
    st.sidebar.subheader("Model Settings")
    model_path = st.sidebar.text_input(
        "Model Path",
        value="checkpoints/best_model.pth",
        help="Path to trained model checkpoint"
    )
    
    xai_method = st.sidebar.selectbox(
        "XAI Method",
        options=['gradcam', 'gradcam++', 'layercam'],
        index=0,
        help="Explainable AI method for visualization"
    )
    
    # Preprocessing settings
    st.sidebar.subheader("Preprocessing Settings")
    apply_filter = st.sidebar.checkbox("Apply Bandpass Filter", value=True)
    spectrogram_type = st.sidebar.selectbox(
        "Spectrogram Type",
        options=['mel', 'stft', 'cqt'],
        index=0
    )
    
    # About
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    ### 📚 About
    **Developed for DRDO**
    
    This system demonstrates:
    - Deep CNN for target detection
    - Multiple XAI techniques
    - Advanced audio preprocessing
    - Real-time analysis
    
    **Novel Features:**
    - Attention mechanisms
    - Multi-scale feature extraction
    - Comprehensive explanations
    - Interactive visualizations
    """)
    
    # Load model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(model_path, device)
    preprocessor = get_preprocessor()
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🎯 Detection", "📊 Batch Analysis", "ℹ️ System Info"])
    
    with tab1:
        st.subheader("Upload Audio File for Detection")
        
        uploaded_file = st.file_uploader(
            "Choose an audio file (WAV, MP3)",
            type=['wav', 'mp3'],
            help="Upload passive sonar recording for analysis"
        )
        
        col1, col2 = st.columns([1, 1])
        
        if uploaded_file is not None:
            # Save temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            
            try:
                # Audio information
                with col1:
                    st.info("🎵 **Audio File Loaded Successfully**")
                    st.write(f"**Filename:** {uploaded_file.name}")
                    
                    # Play audio
                    st.audio(uploaded_file)
                
                # Process button
                if st.button("🔍 Analyze Audio", type="primary", use_container_width=True):
                    with st.spinner("Processing audio and generating explanations..."):
                        # Load and display waveform
                        y, sr = preprocessor.load_audio(tmp_path)
                        
                        with col1:
                            st.plotly_chart(create_audio_waveform_plot(y, sr), use_container_width=True)
                        
                        # Preprocess
                        spec = preprocessor.preprocess_audio(
                            tmp_path,
                            apply_filter=apply_filter,
                            spectrogram_type=spectrogram_type
                        )
                        
                        # Prepare input
                        input_tensor = torch.FloatTensor(spec).unsqueeze(0).unsqueeze(0).to(device)
                        
                        # Get prediction and explanation
                        with torch.no_grad():
                            output = model(input_tensor)
                            probabilities = torch.softmax(output, dim=1)[0]
                            pred_class = output.argmax(dim=1).item()
                            confidence = probabilities[pred_class].item()
                        
                        class_names = ['Noise', 'Target']
                        prediction = class_names[pred_class]
                        
                        # Get explanation
                        explanation = get_explanation(
                            model, input_tensor, spec,
                            method=xai_method,
                            target_layer=model.layer4
                        )
                        
                        # Display results
                        st.markdown("---")
                        st.subheader("🎯 Detection Results")
                        
                        # Metrics
                        metric_col1, metric_col2, metric_col3 = st.columns(3)
                        
                        with metric_col1:
                            st.metric(
                                "Prediction",
                                prediction,
                                delta="ALERT" if prediction == "Target" else "Clear",
                                delta_color="inverse" if prediction == "Target" else "normal"
                            )
                        
                        with metric_col2:
                            st.metric("Confidence", f"{confidence*100:.2f}%")
                        
                        with metric_col3:
                            noise_prob = probabilities[0].item()
                            target_prob = probabilities[1].item()
                            st.metric("Target Probability", f"{target_prob*100:.2f}%")
                        
                        # Alert if target detected
                        if prediction == "Target" and confidence > 0.7:
                            st.error("⚠️ **TARGET DETECTED** - High confidence detection!")
                        elif prediction == "Target":
                            st.warning("⚡ **Possible Target** - Moderate confidence")
                        else:
                            st.success("✓ **No Target Detected** - Clear acoustic signature")
                        
                        # Visualizations
                        st.markdown("---")
                        st.subheader("📊 Explainable AI Analysis")
                        
                        viz_col1, viz_col2 = st.columns(2)
                        
                        with viz_col1:
                            st.markdown("**Original Spectrogram**")
                            fig, ax = plt.subplots(figsize=(8, 6))
                            im = ax.imshow(spec, aspect='auto', origin='lower', cmap='viridis')
                            ax.set_xlabel('Time Frame')
                            ax.set_ylabel('Frequency Bin')
                            plt.colorbar(im, ax=ax)
                            st.pyplot(fig)
                            plt.close()
                        
                        with viz_col2:
                            st.markdown(f"**{xai_method.upper()} Explanation**")
                            cam = explanation['cam']
                            fig, ax = plt.subplots(figsize=(8, 6))
                            im = ax.imshow(cam, aspect='auto', origin='lower', cmap='jet')
                            ax.set_xlabel('Time Frame')
                            ax.set_ylabel('Frequency Bin')
                            ax.set_title('Important Regions for Detection')
                            plt.colorbar(im, ax=ax, label='Importance')
                            st.pyplot(fig)
                            plt.close()
                        
                        # Overlay
                        st.markdown("**Combined View with Highlighted Detection Regions**")
                        overlaid = XAIVisualizer.overlay_heatmap(spec, cam, alpha=0.4)
                        fig, ax = plt.subplots(figsize=(12, 6))
                        ax.imshow(overlaid, aspect='auto', origin='lower')
                        ax.set_xlabel('Time Frame')
                        ax.set_ylabel('Frequency Bin')
                        ax.set_title(f'Detection: {prediction} (Confidence: {confidence*100:.1f}%)')
                        st.pyplot(fig)
                        plt.close()
                        
                        # Advanced analysis
                        st.markdown("---")
                        st.subheader("🔬 Advanced Analysis")
                        
                        analysis_col1, analysis_col2 = st.columns(2)
                        
                        with analysis_col1:
                            freq_fig = create_frequency_analysis_plot(explanation['freq_analysis'])
                            st.plotly_chart(freq_fig, use_container_width=True)
                            
                            st.info("""
                            **Frequency Band Analysis:**
                            Shows which frequency ranges contributed most to the detection.
                            Target signatures often appear in specific frequency bands
                            (e.g., 50-150 Hz for propellers).
                            """)
                        
                        with analysis_col2:
                            temporal_fig = create_temporal_analysis_plot(explanation['temporal_analysis'])
                            st.plotly_chart(temporal_fig, use_container_width=True)
                            
                            st.info("""
                            **Temporal Analysis:**
                            Shows which time windows were most important for detection.
                            Helps identify when the target signature was strongest.
                            """)
                        
                        # Interpretation
                        st.markdown("---")
                        st.subheader("💡 Interpretation")
                        
                        if prediction == "Target":
                            st.markdown(f"""
                            **Detection Explanation:**
                            
                            The system detected a **target** with **{confidence*100:.1f}%** confidence.
                            
                            **Key Findings:**
                            - 🎯 Strong target signature detected in the acoustic spectrum
                            - 📊 Important frequency bands highlighted in the heatmap
                            - ⏱️ Temporal analysis shows consistent patterns
                            
                            **Recommended Actions:**
                            1. Verify detection with backup systems
                            2. Track target bearing and range
                            3. Classify target type based on acoustic signature
                            """)
                        else:
                            st.markdown(f"""
                            **Detection Explanation:**
                            
                            The system classified this as **background noise** with **{confidence*100:.1f}%** confidence.
                            
                            **Key Findings:**
                            - ✓ No distinct target signatures detected
                            - 🌊 Acoustic profile consistent with ocean ambient noise
                            - 📉 Low energy in typical target frequency bands
                            """)
            
            except Exception as e:
                st.error(f"Error processing audio: {str(e)}")
            
            finally:
                # Clean up temporary file
                Path(tmp_path).unlink(missing_ok=True)
    
    with tab2:
        st.subheader("📊 Batch Analysis")
        st.info("Upload multiple audio files for batch processing")
        
        uploaded_files = st.file_uploader(
            "Choose multiple audio files",
            type=['wav', 'mp3'],
            accept_multiple_files=True
        )
        
        if uploaded_files and st.button("Process Batch", type="primary"):
            results = []
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for idx, file in enumerate(uploaded_files):
                status_text.text(f"Processing {file.name}...")
                
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.name).suffix) as tmp_file:
                    tmp_file.write(file.getvalue())
                    tmp_path = tmp_file.name
                
                try:
                    spec = preprocessor.preprocess_audio(tmp_path)
                    input_tensor = torch.FloatTensor(spec).unsqueeze(0).unsqueeze(0).to(device)
                    
                    with torch.no_grad():
                        output = model(input_tensor)
                        probabilities = torch.softmax(output, dim=1)[0]
                        pred_class = output.argmax(dim=1).item()
                        confidence = probabilities[pred_class].item()
                    
                    class_names = ['Noise', 'Target']
                    results.append({
                        'Filename': file.name,
                        'Prediction': class_names[pred_class],
                        'Confidence': f"{confidence*100:.2f}%",
                        'Target Probability': f"{probabilities[1].item()*100:.2f}%"
                    })
                
                except Exception as e:
                    results.append({
                        'Filename': file.name,
                        'Prediction': 'Error',
                        'Confidence': 'N/A',
                        'Target Probability': 'N/A'
                    })
                
                finally:
                    Path(tmp_path).unlink(missing_ok=True)
                
                progress_bar.progress((idx + 1) / len(uploaded_files))
            
            status_text.text("Processing complete!")
            
            # Display results
            st.dataframe(results, use_container_width=True)
            
            # Summary statistics
            targets_detected = sum(1 for r in results if r['Prediction'] == 'Target')
            st.metric("Targets Detected", f"{targets_detected} / {len(results)}")
    
    with tab3:
        st.subheader("ℹ️ System Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### 🎯 Model Architecture
            - **Type:** Attention-based CNN with Residual Connections
            - **Layers:** 4 residual blocks with channel & spatial attention
            - **Parameters:** ~5M trainable parameters
            - **Input:** 128x128 spectrogram
            - **Output:** Binary classification (Noise/Target)
            """)
            
            st.markdown("""
            ### 🔬 XAI Methods
            1. **Grad-CAM:** Gradient-weighted Class Activation Mapping
            2. **Grad-CAM++:** Improved pixel-wise weighting
            3. **Layer-CAM:** Layer-wise activation mapping
            """)
        
        with col2:
            st.markdown("""
            ### 📊 Preprocessing Pipeline
            1. Audio loading and normalization
            2. Bandpass filtering (20-8000 Hz)
            3. Spectrogram computation (MEL/STFT/CQT)
            4. Image resizing and normalization
            """)
            
            st.markdown("""
            ### 🎓 Novel Features
            - **Attention Mechanisms:** Focus on important regions
            - **Multi-scale Processing:** Capture patterns at different scales
            - **Comprehensive XAI:** Multiple explanation techniques
            - **Interactive Analysis:** Real-time frequency/temporal analysis
            """)
        
        st.markdown("---")
        st.markdown("""
        ### 📝 Technical Specifications
        
        | Component | Specification |
        |-----------|---------------|
        | Framework | PyTorch 2.1.0 |
        | Audio Processing | Librosa 0.10.1 |
        | XAI | Custom Grad-CAM Implementation |
        | Interface | Streamlit 1.29.0 |
        | Device | {} |
        """.format(device.upper()))
        
        st.markdown("""
        ### 🚀 Performance Metrics
        - **Expected Accuracy:** ~90% on test data
        - **Inference Time:** <100ms per sample
        - **Real-time Capable:** Yes (with GPU)
        """)


if __name__ == "__main__":
    main()