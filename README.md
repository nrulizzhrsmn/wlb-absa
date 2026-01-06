# Aspect-Based Sentiment Analysis on Work-Life Balance

## Project Overview
This project focuses on analyzing employee feedback to understand sentiment across key **Work-Life Balance (WLB) aspects** using Natural Language Processing (NLP) and machine learning techniques.

The project is intentionally divided into **two main parts**:
1. **Data preparation & analysis (Jupyter Notebook)**
2. **Interactive application (Streamlit) for trsting the machine learning model**

This structure reflects a real-world workflow where exploratory analysis and model preparation are performed first, followed by deployment in an application layer.

---

## Project Structure & Workflow

### **Part 1: Data Processing & Analysis (Jupyter Notebook)**
 **`mainFull.ipynb`**

This notebook is the **core of the project** and must be executed first.

It includes:
- Data cleaning and preprocessing of employee feedback datasets
- Text normalization (tokenization, stopword removal, lemmatization, spell correction, emoji handling)
- Aspect-based sentiment analysis
- Sentence embeddings generation using **Sentence-BERT**
- Training and evaluation of sentiment/aspect classifiers
- Exploratory data analysis and result visualization using **Matplotlib** and **Plotly**

All intermediate results, insights, and visualizations are produced and inspected directly within this notebook.

**Important:**  
- `mainFull.ipynb` must be run completely before running the Streamlit application, as it generates the required processed data and model artifacts.

---

### **Part 2: Application Layer (Streamlit)** **`newapp.py`**

This file contains the **Streamlit application**, which builds on the outputs generated in `mainFull.ipynb`.

The application is designed **to test the trained machine learning model**, without interacting with the notebook or codebase directly.

The app supports:
- **Single text input**, allowing users to test sentiment and aspect predictions on individual feedback entries
- **Bulk input via CSV or Excel files**, enabling batch analysis of multiple feedback records at once

The application:
- Loads the processed data and trained models
- Performs analysis using the trained classifiers
- Displays sentiment analysis results and work-life balance insights in an interactive and user-friendly interface

This separation demonstrates how machine learning experiments can be translated into a practical tool for analysis and testing.

## Technologies & Tools
- **Python**
- **Sentence-BERT (SentenceTransformers)**
- **Scikit-learn**
- **PyTorch**
- **NLTK**
- **Matplotlib & Plotly**
- **Streamlit**


## How to Run the Project

### 1. Environment Setup
pip install -r requirements.txt

### 2. Run Data Processing & Analysis
Open and run: mainFull.ipynb
Ensure all cells complete successfully.

### 3. Run the Streamlit Application
streamlit run newapp.py

## Notes on Files

* Model files, embeddings, and intermediate artifacts are **generated during execution** and are not included in this repository.

## Purpose

This project is to demonstrate:

* Applied NLP and machine learning skills
* End-to-end workflow from data preprocessing to application deployment
* Practical handling of real-world text data for sentiment analysis
