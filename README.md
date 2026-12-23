
# AI-Based Insulator Fault Detection

An AI-powered web application using YOLOv8m and Streamlit to detect insulator faults.

## Features
- Detects broken insulators
- Detects pollution flashover
- Displays bounding boxes and confidence scores
- Provides fault explanations and solutions
- Supports multiple image uploads

## Model Weights
Download the trained `best.pt` model:

[Download best.pt](https://drive.google.com/file/d/1REM0g-avD6qMDud0J22qNRZp2FKpryRB/view?usp=sharing)

Place `best.pt` in the project directory before running the application.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app_redesigned.py
```
