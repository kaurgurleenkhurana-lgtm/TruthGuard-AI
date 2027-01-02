# 🛡️ TruthGuard AI
### AI-Powered Fake News Detection System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Flask-3.1-black?style=for-the-badge&logo=flask" />
  <img src="https://img.shields.io/badge/Machine%20Learning-SVM-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Status-Active-success?style=for-the-badge" />
</p>

<p align="center">
  <b>Stop. Think. Verify.</b><br>
  Making digital information safer through Artificial Intelligence.
</p>

---

## 🌐 About The Project

**TruthGuard AI** is an intelligent web-based application that uses Machine Learning and Natural Language Processing (NLP) to identify potentially misleading or authentic news content.

In today's digital world, misinformation spreads rapidly. TruthGuard AI helps users evaluate news articles by analyzing their textual content and predicting whether the submitted news is **Fake News**, **Real News**, or **Needs Verification**.

Our goal is to encourage responsible information sharing and smarter digital awareness.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🔍 Fake News Detection | Predicts whether submitted news is fake or real. |
| 📊 Confidence Analysis | Displays confidence information for predictions. |
| ⚠️ Needs Verification | Flags uncertain predictions for further checking. |
| 🔐 User Authentication | Secure registration, login and logout. |
| 📧 Email OTP Verification | OTP-based password recovery through email. |
| 📈 Prediction Dashboard | Provides an organized prediction experience. |
| 🗄️ Database Integration | Supports SQLite locally and PostgreSQL online. |
| 📱 Responsive Interface | User-friendly web experience. |

---

## 🧠 Machine Learning Behind TruthGuard AI

TruthGuard AI uses a **Calibrated Linear Support Vector Machine (SVM)** classifier.

### NLP & Model Pipeline

- Word-level TF-IDF Vectorization
- Character-level TF-IDF Vectorization
- FeatureUnion for combined text features
- Calibrated Linear SVM Classification

### 📊 Model Evaluation

| Test data (held back from training) | Accuracy |
|---|---:|
| Full articles | **98.5%** |
| Short passages (15–50 words) | **92.7%** |

The earlier model relied on the word "Reuters", which appeared in almost all real articles. Such source markers are now removed before training, and short passages are included in the training data.

> The app answers "Real" or "Fake" only when the model score is at least 95%; otherwise it shows "Needs Verification". The model identifies text patterns and does not verify facts. It may be wrong on Indian, recent or unfamiliar news
---

## 🛠️ Technology Stack

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,flask,html,css,js,git,github" />
</p>

| Layer | Technology |
|---|---|
| Language | Python |
| Backend | Flask |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF |
| Classifier | Calibrated Linear SVM |
| Frontend | HTML, CSS, JavaScript |
| Database | SQLite / PostgreSQL |
| Email API | Brevo |
| Deployment | Render |
| Database Hosting | Neon |

---

## 📁 Project Structure

```text
TruthGuard-AI/
│
├── app.py
├── requirements.txt
├── .gitignore
│
├── dataset/
│   ├── Fake.csv
│   └── True.csv
│
├── models/
│   └── fake_news_pipeline_v2.pkl
│
├── outputs/
│   └── processed_news.csv
│
└── web/
    ├── templates/
    │   └── index.html
    │
    └── static/
        ├── css/
        ├── js/
        └── images/
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/kaurgurleenkhurana-lgtm/TruthGuard-AI.git
```

### 2. Navigate to the Project

```bash
cd TruthGuard-AI
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

**Windows:**

```powershell
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Environment Variables

Create a `.env` file in the project root:

```env
SECRET_KEY=your_secret_key
BREVO_API_KEY=your_brevo_api_key
BREVO_SENDER_EMAIL=your_verified_email
BREVO_SENDER_NAME=TruthGuard AI
SESSION_COOKIE_SECURE=False
```

For production, configure your PostgreSQL `DATABASE_URL` through the hosting platform's environment settings.

🔒 **Security:** Never upload `.env`, API keys, passwords or database credentials to GitHub.

### 7. Run the Application

```bash
python app.py
```

Open your browser:

```text
http://127.0.0.1:5000
```

---

## 🚀 Deployment

TruthGuard AI is designed for deployment using:

- **Render** – Web application hosting
- **Neon PostgreSQL** – Cloud database
- **Brevo** – Email OTP delivery

**Render configuration:**

```text
Build Command:
pip install -r requirements.txt

Start Command:
gunicorn app:app
```

---

## 🔮 Future Enhancements

- 🌍 Multilingual fake news detection
- 🔗 Integration with fact-checking APIs
- ⚡ Real-time news verification
- 🧠 Improved model generalization
- 📊 Advanced analytics and explainable AI

---

## ⚠️ Disclaimer

TruthGuard AI is an educational AI/ML project. Its predictions are automated text classifications and should not be considered definitive proof of the authenticity of any news article.

Always verify important information using reliable sources.

---

## 👩‍💻 Developed By

### **Gurleen Kaur**
🎓 BCA Student | 💻 AI/ML Enthusiast

---

<p align="center">
  ⭐ If you find this project interesting, consider giving it a star! ⭐
  <br><br>
  <b>TRUTH MATTERS. VERIFY BEFORE YOU SHARE. 🛡️</b>
</p>
