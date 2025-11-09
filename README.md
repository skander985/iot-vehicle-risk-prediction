# 🚗 IoT Vehicle Risk Prediction

This project provides a **FastAPI-based machine learning application** that predicts road accident risk.  
It is part of the **IoT Connected Vehicle System** project.

---

## ⚙️ Run Locally

### 1️⃣ Clone the repository
```bash
git clone https://github.com/skander985/iot-vehicle-risk-prediction.git
cd iot-vehicle-risk-prediction
```

### 2️⃣ Create and activate a virtual environment
```bash
python -m venv venv
venv\Scripts\activate      # On Windows
# source venv/bin/activate  # On macOS/Linux
```

### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Download the dataset
Download the **US Accidents Dataset** from Kaggle:  
👉 https://www.kaggle.com/sobhanmoosavi/us-accidents

Save it in the project folder as:
```
us_accidents.csv
```

### 5️⃣ Train the model
Run the training script to generate the model file:
```bash
python train.py
```

This will create:
```
risk_model_cpu.pkl
```

### 6️⃣ Run the FastAPI server
```bash
python main.py
```
or
```bash
uvicorn main:app --reload
```

### 7️⃣ Access the API
- Swagger UI: http://127.0.0.1:8000/docs  
- Root URL: http://127.0.0.1:8000

---

## 🧠 Features
- Machine Learning model for road accident risk prediction  
- FastAPI backend for RESTful API access  
- Integration-ready for IoT Connected Vehicle Systems  
- Easily deployable locally or on cloud infrastructure  

---

## 📂 Project Structure
```
iot-vehicle-risk-prediction/
│
├── main.py                 # FastAPI application
├── train.py                # Model training script
├── requirements.txt        # Python dependencies
├── risk_model_cpu.pkl      # Trained model (generated)
├── us_accidents.csv        # Dataset (to be added)
└── README.md               # Project documentation
```

---

## 🧑‍💻 Author
**Skander Ben Amor**  
📧 [skander985@gmail.com](mailto:skander985@gmail.com)  
🔗 [GitHub Profile](https://github.com/skander985)

---

## 📜 License
This project is licensed under the [MIT License](LICENSE).

---
