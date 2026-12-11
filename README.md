# FaceGuard AI
### Automated Classroom Attendance System Using Face Recognition and Anti-Spoofing

FaceGuard AI is an automated classroom attendance system designed to reduce manual attendance effort and prevent proxy attendance using face recognition, anti-spoofing techniques, and biometric data protection.

## Project Overview

The system combines facial recognition with liveness detection to verify student identities before recording attendance. It also incorporates security and privacy measures to protect biometric information.

## Key Features

- **Face Recognition:** Identifies enrolled students using facial embeddings.
- **Face Detection:** Uses MTCNN for face detection.
- **FaceNet Embeddings:** Extracts facial features for identity matching.
- **Anti-Spoofing:** Uses EAR-based blink detection and LBP texture analysis.
- **Automated Attendance:** Records attendance after successful verification.
- **Biometric Security:** Includes encrypted biometric storage.
- **Student Management:** Supports student enrollment and management.
- **Attendance Records:** Maintains attendance information.
- **Model Evaluation:** Provides evaluation and performance analysis.

## Technologies Used

- Python
- React
- TypeScript
- FaceNet
- MTCNN
- OpenCV
- Streamlit / Web Interface
- SQLite
- PyTest

## Project Structure

```text
FaceGuard-AI/
│
├── docs/
├── frontend/
├── src/
├── tests/
├── app.py
├── server.py
├── config.py
├── encryption.py
├── requirements.txt
├── package.json
├── pytest.ini
├── .env.example
├── .gitignore
├── DATASET_DESCRIPTION.md
├── CCP_PROJECT_REPORT.md
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/mariumiyy/FaceGuard-AI.git
cd FaceGuard-AI
```

### 2. Set Up Python Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Frontend Dependencies

Navigate to the frontend directory and install the dependencies using npm.

```bash
cd frontend
npm install
```

Use the project's configured development script to start the frontend.

## Testing

Run the automated tests using:

```bash
pytest -v
```

## Security and Privacy

- Biometric information is protected using encryption mechanisms.
- Environment variables are used for sensitive configuration.
- Private keys, local databases, and personal biometric data should not be uploaded to the repository.
- Student consent and responsible handling of biometric information are important considerations.

## Project Documentation

Additional project documentation is available in the `docs/` directory and the repository root, including:

- Dataset Description
- Consent Form Template
- Project Report
- Demo Presentation Outline
- Individual Contribution Template

## Academic Project

**Course:** Artificial Intelligence  
**Project:** FaceGuard – Automated Classroom Attendance System  
**Department:** Computer Science  
**University:** Bahria University, Lahore Campus

## Contributors

- Areeba Fatima
- Janeeta Khalil
- Marium Javed

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
