"""
IBS Prediction Model Deployment Application
============================================
A Streamlit application for deploying trained IBS prediction models.
Supports both Logistic Regression and Random Forest classifiers.

Author: Clinical Informatics Team
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from io import BytesIO
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="IBS Prediction Tool",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .high-risk {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
    }
    .low-risk {
        background-color: #e8f5e9;
        border-left: 5px solid #4caf50;
    }
    .metric-card {
        background-color: #f5f5f5;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables"""
    if 'preprocessor' not in st.session_state:
        st.session_state.preprocessor = None
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'model_type' not in st.session_state:
        st.session_state.model_type = None
    if 'feature_names' not in st.session_state:
        st.session_state.feature_names = None

def load_preprocessor(uploaded_file=None, use_sample=False):
    """Load the preprocessing pipeline"""
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=UserWarning)

            if use_sample:
                # Load from sample_data folder
                preprocessor = joblib.load('sample_data/preprocessor.joblib')
            else:
                # Load from uploaded file
                preprocessor = joblib.load(BytesIO(uploaded_file.read()))

        st.session_state.preprocessor = preprocessor

        # Extract feature names from the preprocessor
        if hasattr(preprocessor, 'feature_names_in_'):
            st.session_state.feature_names = list(preprocessor.feature_names_in_)

        source = "sample data" if use_sample else "uploaded file"
        return True, f"Preprocessor loaded successfully from {source}!"
    except Exception as e:
        return False, f"Error loading preprocessor: {str(e)}"

def load_model(uploaded_file=None, use_sample=False, model_choice="logistic"):
    """Load the trained model"""
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=UserWarning)

            if use_sample:
                # Load from sample_data folder
                if model_choice == "logistic":
                    model = joblib.load('sample_data/logistic_regression_model.joblib')
                else:
                    model = joblib.load('sample_data/random_forest_model.joblib')
            else:
                # Load from uploaded file
                model = joblib.load(BytesIO(uploaded_file.read()))

        st.session_state.model = model

        # Determine model type
        model_name = model.__class__.__name__
        if 'Logistic' in model_name:
            st.session_state.model_type = "Logistic Regression"
        elif 'RandomForest' in model_name or 'Forest' in model_name:
            st.session_state.model_type = "Random Forest"
        else:
            st.session_state.model_type = model_name

        source = "sample data" if use_sample else "uploaded file"
        return True, f"Model loaded successfully from {source}! Type: {st.session_state.model_type}"
    except Exception as e:
        return False, f"Error loading model: {str(e)}"

def create_gauge_chart(probability, threshold=0.5):
    """Create a gauge chart for prediction probability"""
    
    # Determine color based on probability
    if probability < 0.3:
        color = "green"
    elif probability < 0.7:
        color = "orange"
    else:
        color = "red"
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = probability * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "IBS Risk Probability", 'font': {'size': 24}},
        delta = {'reference': threshold * 100, 'increasing': {'color': "red"}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 30], 'color': '#e8f5e9'},
                {'range': [30, 70], 'color': '#fff3e0'},
                {'range': [70, 100], 'color': '#ffebee'}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': threshold * 100
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=50, b=20),
        font={'color': "darkblue", 'family': "Arial"}
    )
    
    return fig

def get_feature_importance_plot(model, feature_names):
    """Create feature importance plot for tree-based models"""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        fig = go.Figure([go.Bar(
            x=importances[indices],
            y=[feature_names[i] for i in indices],
            orientation='h',
            marker=dict(
                color=importances[indices],
                colorscale='Blues',
                showscale=True
            )
        )])
        
        fig.update_layout(
            title="Feature Importance",
            xaxis_title="Importance",
            yaxis_title="Feature",
            height=400,
            margin=dict(l=20, r=20, t=50, b=20)
        )
        
        return fig
    return None

def create_prediction_explanation(probability, input_data):
    """Generate clinical interpretation of prediction"""
    
    risk_level = "HIGH" if probability >= 0.5 else "LOW"
    risk_class = "high-risk" if probability >= 0.5 else "low-risk"
    
    st.markdown(f"""
    <div class="prediction-box {risk_class}">
        <h3>Clinical Prediction: {risk_level} RISK</h3>
        <p><strong>Probability of IBS:</strong> {probability:.1%}</p>
        <p><strong>Clinical Interpretation:</strong></p>
    """, unsafe_allow_html=True)
    
    if probability >= 0.7:
        st.markdown("""
        - **High probability** of IBS presentation
        - Consider comprehensive GI evaluation
        - Review Rome IV criteria
        - Assess need for additional diagnostic workup
        """)
    elif probability >= 0.5:
        st.markdown("""
        - **Moderate probability** of IBS
        - Clinical correlation recommended
        - Consider symptom severity and duration
        - May warrant further evaluation
        """)
    elif probability >= 0.3:
        st.markdown("""
        - **Low-moderate probability** of IBS
        - Monitor symptoms
        - Lifestyle modifications may be beneficial
        - Re-evaluate if symptoms persist
        """)
    else:
        st.markdown("""
        - **Low probability** of IBS
        - Symptoms less consistent with IBS
        - Consider alternative diagnoses if symptomatic
        - Standard health maintenance recommended
        """)
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Risk factors present
    st.markdown("### Key Clinical Factors")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if input_data['Stress_Level'] >= 7:
            st.warning(f"🔸 High stress level: {input_data['Stress_Level']}/10")
        if input_data['Fiber_Intake'] < 15:
            st.warning(f"🔸 Low fiber intake: {input_data['Fiber_Intake']} g/day")
        if input_data['Stool_Frequency'] >= 4:
            st.warning(f"🔸 Elevated stool frequency: {input_data['Stool_Frequency']}/day")
    
    with col2:
        if input_data['Fiber_Intake'] >= 25:
            st.success(f"✓ Adequate fiber intake: {input_data['Fiber_Intake']} g/day")
        if input_data['Stress_Level'] <= 4:
            st.success(f"✓ Low stress level: {input_data['Stress_Level']}/10")
        if input_data['Exercise_Frequency'] == "Regular":
            st.success(f"✓ Regular exercise pattern")

def main():
    """Main application function"""
    
    initialize_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">🏥 IBS Prediction Clinical Decision Support Tool</h1>',
                unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Machine Learning-Based Risk Assessment for Irritable Bowel Syndrome</p>',
                unsafe_allow_html=True)

    # Prominent educational notice
    st.warning("""
    ⚠️ **EDUCATIONAL DEMONSTRATION ONLY**

    This application uses **synthetic sample data** for teaching purposes about data science and AI in healthcare.
    While the machine learning methods and clinical framework demonstrated here are appropriate for real-world
    applications, the included sample models were trained on synthetically generated data.

    **For Educational Use:** This tool is designed to teach concepts in clinical predictive modeling,
    feature engineering, and AI deployment in healthcare settings.

    **Not for Clinical Use:** Do not use this tool or the sample models for actual patient care or clinical decisions.
    """)
    st.markdown("---")
    
    # Sidebar for model loading
    with st.sidebar:
        st.header("🔧 Model Configuration")

        st.markdown("---")
        st.subheader("Data Source Selection")
        data_source = st.radio(
            "Choose data source:",
            options=["Use Sample Data", "Upload Custom Files"],
            help="Select whether to use pre-loaded sample models or upload your own"
        )

        use_sample = (data_source == "Use Sample Data")

        st.markdown("---")

        if use_sample:
            # Sample data section
            st.subheader("📦 Sample Data Options")

            st.info("🎓 **Educational Sample Data**\n\nUsing pre-loaded models trained on synthetic data from the sample_data folder. These models demonstrate the methodology but should not be used for actual clinical decisions.")

            # Load preprocessor button
            if st.button("Load Sample Preprocessor", use_container_width=True):
                success, message = load_preprocessor(use_sample=True)
                if success:
                    st.success(message)
                else:
                    st.error(message)

            st.markdown("---")

            # Model selection
            model_choice = st.selectbox(
                "Select Model Type:",
                options=["Logistic Regression", "Random Forest"],
                help="Choose which sample model to use"
            )

            model_key = "logistic" if model_choice == "Logistic Regression" else "random_forest"

            if st.button(f"Load Sample {model_choice}", use_container_width=True):
                success, message = load_model(use_sample=True, model_choice=model_key)
                if success:
                    st.success(message)
                else:
                    st.error(message)

        else:
            # Upload section
            st.subheader("1. Load Preprocessor")
            preprocessor_file = st.file_uploader(
                "Upload preprocessor.joblib",
                type=['joblib'],
                key='preprocessor_upload',
                help="Upload the fitted preprocessing pipeline"
            )

            if preprocessor_file is not None:
                if st.session_state.preprocessor is None:
                    success, message = load_preprocessor(uploaded_file=preprocessor_file)
                    if success:
                        st.success(message)
                    else:
                        st.error(message)

            st.markdown("---")
            st.subheader("2. Load Model")
            model_file = st.file_uploader(
                "Upload model.joblib",
                type=['joblib'],
                key='model_upload',
                help="Upload either logistic_regression_model.joblib or random_forest_model.joblib"
            )

            if model_file is not None:
                if st.session_state.model is None or st.button("Reload Model"):
                    success, message = load_model(uploaded_file=model_file)
                    if success:
                        st.success(message)
                    else:
                        st.error(message)
        
        # Model info
        if st.session_state.model is not None:
            st.markdown("---")
            st.subheader("📊 Model Information")
            st.info(f"**Type:** {st.session_state.model_type}")
            
            if hasattr(st.session_state.model, 'n_estimators'):
                st.info(f"**Trees:** {st.session_state.model.n_estimators}")
            
            if st.session_state.feature_names:
                st.info(f"**Features:** {len(st.session_state.feature_names)}")
        
        st.markdown("---")
        st.markdown("""
        ### ℹ️ Instructions
        **Using Sample Data:**
        1. Select "Use Sample Data"
        2. Click "Load Sample Preprocessor"
        3. Choose model type and click load
        4. Enter patient data
        5. Click 'Generate Prediction'

        **Using Custom Files:**
        1. Select "Upload Custom Files"
        2. Upload your preprocessor file
        3. Upload your trained model
        4. Enter patient data
        5. Click 'Generate Prediction'

        ### 📚 Model Details
        - **Target:** IBS Presence
        - **Algorithm:** Supervised Classification
        - **Features:** 9 clinical variables
        """)
    
    # Main content area
    if st.session_state.preprocessor is None or st.session_state.model is None:
        st.warning("⚠️ Please load both the preprocessor and model using the sidebar to begin. You can use sample data or upload your own files.")
        
        # Show example data structure
        st.markdown("### Expected Data Structure")
        example_df = pd.DataFrame({
            'Age': [45],
            'Sex_at_birth': ['Female'],
            'BMI': [25.0],
            'Fiber_Intake': [20.0],
            'Alcohol_Consumption': ['Moderate'],
            'Smoking_Status': ['Never'],
            'Stress_Level': [5],
            'Exercise_Frequency': ['Regular'],
            'Stool_Frequency': [2]
        })
        st.dataframe(example_df, use_container_width=True)
        
    else:
        # Input form
        st.header("📝 Patient Data Entry")
        
        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.subheader("Demographics")
                age = st.number_input(
                    "Age (years)",
                    min_value=18,
                    max_value=100,
                    value=45,
                    help="Patient age in years (18-100)"
                )
                
                sex = st.selectbox(
                    "Sex at Birth",
                    options=["Male", "Female"],
                    help="Biological sex at birth"
                )
                
                bmi = st.number_input(
                    "BMI (kg/m²)",
                    min_value=15.0,
                    max_value=50.0,
                    value=25.0,
                    step=0.1,
                    help="Body Mass Index (15-50)"
                )
            
            with col2:
                st.subheader("Lifestyle Factors")
                fiber = st.number_input(
                    "Fiber Intake (g/day)",
                    min_value=0.0,
                    max_value=50.0,
                    value=20.0,
                    step=0.5,
                    help="Daily fiber intake in grams"
                )
                
                alcohol = st.selectbox(
                    "Alcohol Consumption",
                    options=["None", "Moderate", "Heavy"],
                    help="Alcohol consumption pattern"
                )
                
                smoking = st.selectbox(
                    "Smoking Status",
                    options=["Never", "Former", "Current"],
                    help="Current smoking status"
                )
            
            with col3:
                st.subheader("Clinical Parameters")
                stress = st.slider(
                    "Stress Level",
                    min_value=1,
                    max_value=10,
                    value=5,
                    help="Self-reported stress level (1=low, 10=high)"
                )
                
                exercise = st.selectbox(
                    "Exercise Frequency",
                    options=["None", "Occasional", "Regular"],
                    help="Exercise frequency pattern"
                )
                
                stool_freq = st.number_input(
                    "Stool Frequency (per day)",
                    min_value=1,
                    max_value=10,
                    value=2,
                    help="Number of bowel movements per day"
                )
            
            # Submit button
            st.markdown("---")
            submitted = st.form_submit_button("🔍 Generate Prediction", use_container_width=True)
        
        if submitted:
            # Prepare input data
            input_data = {
                'Age': age,
                'Sex_at_birth': sex,
                'BMI': bmi,
                'Fiber_Intake': fiber,
                'Alcohol_Consumption': alcohol,
                'Smoking_Status': smoking,
                'Stress_Level': stress,
                'Exercise_Frequency': exercise,
                'Stool_Frequency': stool_freq
            }
            
            # Create DataFrame
            input_df = pd.DataFrame([input_data])
            
            # Display input summary
            st.markdown("---")
            st.header("📊 Analysis Results")
            
            with st.expander("View Input Data Summary", expanded=False):
                st.dataframe(input_df, use_container_width=True)
            
            try:
                # Preprocess
                input_processed = st.session_state.preprocessor.transform(input_df)
                
                # Get prediction
                prediction = st.session_state.model.predict(input_processed)[0]
                probability = st.session_state.model.predict_proba(input_processed)[0][1]
                
                # Display results
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    # Gauge chart
                    gauge_fig = create_gauge_chart(probability)
                    st.plotly_chart(gauge_fig, use_container_width=True)
                    
                    # Key metrics
                    metric_col1, metric_col2 = st.columns(2)
                    with metric_col1:
                        st.metric(
                            "Prediction",
                            "IBS Present" if prediction == 1 else "No IBS",
                            delta=None
                        )
                    with metric_col2:
                        st.metric(
                            "Confidence",
                            f"{max(probability, 1-probability):.1%}",
                            delta=None
                        )
                
                with col2:
                    # Feature importance (if available)
                    if hasattr(st.session_state.model, 'feature_importances_'):
                        if hasattr(st.session_state.preprocessor, 'get_feature_names_out'):
                            feature_names = st.session_state.preprocessor.get_feature_names_out()
                        else:
                            feature_names = input_df.columns
                        
                        importance_fig = get_feature_importance_plot(
                            st.session_state.model,
                            feature_names
                        )
                        if importance_fig:
                            st.plotly_chart(importance_fig, use_container_width=True)
                    else:
                        # For logistic regression, show coefficients
                        if hasattr(st.session_state.model, 'coef_'):
                            coef = st.session_state.model.coef_[0]
                            if hasattr(st.session_state.preprocessor, 'get_feature_names_out'):
                                feature_names = st.session_state.preprocessor.get_feature_names_out()
                            else:
                                feature_names = input_df.columns
                            
                            coef_df = pd.DataFrame({
                                'Feature': feature_names,
                                'Coefficient': coef
                            }).sort_values('Coefficient', key=abs, ascending=False)
                            
                            fig = px.bar(
                                coef_df.head(10),
                                x='Coefficient',
                                y='Feature',
                                orientation='h',
                                title='Top 10 Model Coefficients',
                                color='Coefficient',
                                color_continuous_scale='RdBu_r'
                            )
                            st.plotly_chart(fig, use_container_width=True)
                
                # Clinical interpretation
                st.markdown("---")
                create_prediction_explanation(probability, input_data)
                
                # Export results
                st.markdown("---")
                st.subheader("💾 Export Results")
                
                results_df = pd.DataFrame({
                    'Parameter': ['Age', 'Sex at Birth', 'BMI', 'Fiber Intake', 
                                'Alcohol Consumption', 'Smoking Status', 'Stress Level',
                                'Exercise Frequency', 'Stool Frequency', 
                                'Prediction', 'IBS Probability'],
                    'Value': [age, sex, bmi, fiber, alcohol, smoking, stress, 
                            exercise, stool_freq, 
                            'IBS Present' if prediction == 1 else 'No IBS',
                            f"{probability:.4f}"]
                })
                
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv,
                    file_name=f"ibs_prediction_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
                
            except Exception as e:
                st.error(f"❌ Error during prediction: {str(e)}")
                st.exception(e)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; background-color: #fff3cd; padding: 1.5rem; border-radius: 8px; border: 2px solid #ffc107; margin-top: 2rem;'>
    <h3 style='color: #856404; margin-top: 0;'>⚠️ Important Disclaimer</h3>
    <p style='color: #856404; font-size: 1rem;'><strong>Educational Tool - Synthetic Data:</strong>
    This application is designed for <strong>teaching and demonstration purposes only</strong>.
    The included sample models were trained on <strong>synthetically generated data</strong>, not real patient data.</p>
    <p style='color: #856404; font-size: 0.95rem;'>
    While the machine learning methodologies, clinical frameworks, and deployment approaches demonstrated here
    are appropriate for real-world healthcare applications, this specific implementation should <strong>never be used
    for actual patient care or clinical decision-making</strong>.</p>
    <p style='color: #856404; font-size: 0.9rem;'>
    <strong>For Clinical Deployment:</strong> Real-world applications require training on validated clinical datasets,
    regulatory compliance review, clinical validation studies, and appropriate oversight by qualified healthcare professionals.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
