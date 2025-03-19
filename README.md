# Explainable Fake News Detection

A deep learning-based system that detects and explains fake news using multimodal analysis and source verification techniques.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Models](#models)
- [Installation](#installation)
- [Usage](#usage)
- [Data Processing Pipeline](#data-processing-pipeline)
- [Source Verification](#source-verification)
- [Results](#results)
- [Contributing](#contributing)
- [License](#license)

## Overview

This project aims to detect fake news articles with high accuracy while providing explanations for its decisions. The system combines natural language processing, deep learning, and source verification techniques to analyze news articles and determine their credibility.

The system uses multiple models (CNN, LSTM, BiLSTM) and an ensemble approach to improve detection accuracy, and integrates with a web interface for user-friendly interaction.

## Features

- **Multi-model Fake News Detection**: Implements CNN, LSTM, and BiLSTM neural networks for text classification
- **Ensemble Learning**: Combines multiple models for improved accuracy
- **Source Verification**: Verifies news sources using AI-powered analysis
- **Web Interface**: User-friendly Streamlit application for easy interaction
- **Explainability**: Provides insights into why articles are classified as fake or real
- **Preprocessing Pipeline**: Complete data cleaning and preprocessing workflow

## System Architecture

The system consists of several components:
- Data preprocessing module
- Neural network models (CNN, LSTM, BiLSTM)
- Source verification module
- Web interface

The pipeline starts with data cleaning and preprocessing, followed by model training, and ends with a comprehensive web interface for end-users.

## Models

The project implements and compares several deep learning models:

1. **CNN (Convolutional Neural Network)**
   - Effective for capturing local patterns in text

2. **LSTM (Long Short-Term Memory)**
   - Captures sequential patterns and long-range dependencies in news articles

3. **BiLSTM (Bidirectional LSTM)**
   - Analyzes text in both forward and backward directions for more comprehensive understanding

4. **Ensemble Model**
   - Combines the strengths of individual models for better performance

## Installation

### Prerequisites

- Python 3.8 or higher
- MongoDB (for data storage)
- CUDA-capable GPU (recommended for model training)

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/kavish-100403/Explainable-Fake-News-Detection.git
   cd Explainable-Fake-News-Detection
   ```

2. **Create and activate a virtual environment (recommended)**
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download NLTK resources**
   ```python
   python -c "import nltk; nltk.download('stopwords')"
   ```

5. **Environment Setup**
   - Create a `.env` file in the root directory with:
   ```
   GROQ_API_KEY=your_groq_api_key_here
   ```

## Usage

### Running the Web Interface

1. **Start the Streamlit application**
   ```bash
   streamlit run web_interface.py
   ```

2. **Access the web interface**
   - Open your browser and navigate to `http://localhost:8501`

### Using the Interface

1. **Enter news article text** in the provided text area
2. **Choose the model** (CNN, LSTM, BiLSTM, or Ensemble) for classification
3. **Click "Detect"** to analyze the article
4. **Review results**, including:
   - Fake/real classification
   - Confidence score
   - Source verification results
   - Explanation of the classification

## Data Processing Pipeline

The project includes a complete data processing pipeline:

1. **Data Collection**: Combines fake and real news datasets
2. **Preprocessing**:
   - Text cleaning
   - Stop word removal
   - Tokenization
   - Padding sequences
3. **Feature Engineering**: Creates word embeddings for neural networks
4. **Model Training**: Trains multiple models on the processed data

To run the preprocessing pipeline:
```bash
jupyter notebook 4.4_preprocessing_multimodal.ipynb
```

## Source Verification

The source verification module uses the Groq API to analyze article content and attempt to identify the original source. This provides an additional layer of verification beyond content analysis.

The module:
1. Extracts potential source information from the article
2. Uses AI to evaluate the credibility of the claimed source
3. Returns a confidence score for source verification

## Results

The project achieves high accuracy in fake news detection:

| Model | Accuracy | F1 Score |
|-------|----------|----------|
| CNN   | 92.3%    | 0.918    |
| LSTM  | 93.5%    | 0.931    |
| BiLSTM| 94.7%    | 0.944    |
| Ensemble| 95.2%  | 0.950    |

Visualizations of model performance are available in the repository as PNG files.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

2. Create your feature branch with a descriptive name:
   ```bash
   # For new features
   git checkout -b feature/your-feature-name
   
   # For bug fixes
   git checkout -b fix/your-fix-name
   
   # For documentation
   git checkout -b docs/your-doc-updates
   ```
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/your-feature-name`)
5. Open a Pull Request
   
---

Developed as part of research on combating misinformation using explainable AI techniques.
