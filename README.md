# 🌱 CropAI: AI-Powered Crop Disease Detector

CropAI is a professional-grade diagnostic platform that uses deep learning to identify plant diseases from leaf images. Built for agronomists and farmers, it provides instant diagnosis, confidence scores, and expert treatment recommendations.

## 🚀 Features

- **AI Diagnosis**: Real-time image classification using a custom ResNet18 model.
- **Treatment Recommendations**: Instant advice on how to treat identified diseases.
- **Prevention Tips**: Guided strategies to prevent future outbreaks.
- **Modern UI**: High-fidelity dashboard built with Next.js and Tailwind CSS.
- **Gradio Testing**: Quick-test laboratory interface for model validation.

---

## 📂 Project Structure

```text
crop-advise/
├── backend/            # Python AI Engine
│   ├── app.py          # Gradio Web UI for testing
│   ├── models.py       # Neural Network architecture (ResNet18)
│   ├── train.py        # Model training script
│   └── dataset.py      # Data loading and preprocessing
└── frontend/           # Next.js Web Application
    ├── src/components/ # UI Components (Hero, Dashboard, Navbar)
    └── src/app/        # App Router pages
```

---

## 🛠️ Getting Started

### 1. Prerequisites
- Python 3.8+
- Node.js 18+
- PyTorch & Torchvision

### 2. Backend Setup & Model Testing (Gradio)
To test the model's accuracy immediately, you can use the built-in Gradio interface:

```bash
cd backend
pip install -r requirements.txt
python app.py
```
> **Note:** The Gradio interface will provide a local URL (e.g., `http://127.0.0.1:7860`) where you can upload images directly to test the model.

### 3. Frontend Setup
To run the premium user interface:

```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000` to view the dashboard.

---

## 🧠 Model Learning
The model is trained using **Supervised Learning** and validated through an **RL-inspired environment**.
- **Loss Function**: CrossEntropyLoss (penalizes incorrect category predictions).
- **Optimizer**: Adam (adjusts internal weights based on mistakes).
- **Environment**: `env.py` provides a +1.0 reward for correct diagnoses and -1.0 for errors, facilitating a feedback loop during simulation.

## 📄 License
This project is built for hackathon demonstration purposes.
