# Diabetic Retinopathy Detection

AI-based diabetic retinopathy detection from retinal fundus images using PyTorch and EfficientNet.

The system classifies retinal images into five severity grades and provides role-based panels for Admin, Doctor, Patient and Staff users.

## Screenshots

### Prediction Result
![Prediction Result](prediction_result.png)

### Login
![Login](login.png)

### Admin Panel
![Admin Panel](admin_panel.png)

### Eye Analysis
![Eye Analysis](eye_analysis.png)

### Staff Dashboard
![Staff Dashboard](staff_dashboard.png)

## Features

- Retinal fundus image upload and analysis
- Five-grade diabetic retinopathy classification
- Prediction confidence score
- Role-based login for Admin, Doctor, Patient and Staff
- Patient record management
- Screening result history

## DR Grades

| Grade | Label |
| --- | --- |
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

## Model Performance

| Metric | Score |
| --- | --- |
| Accuracy | 95% |
| Precision | 94% |
| Recall | 93% |

## Tech Stack

- **Deep Learning:** PyTorch, EfficientNet-B0
- **Backend:** Flask
- **Frontend:** HTML, CSS, JavaScript
- **Dataset:** APTOS 2019 Blindness Detection

## Project Structure
- `app.py` - Flask application with role-based login
- `model.py` - EfficientNet-B0 model and prediction
- `train.py` - Model training script
- `requirements.txt` - Project dependencies

## How to Run

Install the dependencies: `pip install -r requirements.txt`

Train the model: `python train.py`

Start the application: `python app.py`

Then open http://localhost:5000 in your browser.

> Model weights are not uploaded due to file size. Run `train.py` to train the model and generate the weights file.

## Demo Login

| Role | Username | Password |
| --- | --- | --- |
| Admin | admin | admin123 |
| Patient | patient | patient123 |
| Staff | staff | staff123 |
