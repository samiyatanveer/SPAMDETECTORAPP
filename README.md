# 📱 SMS Spam Detector

A deep learning web app that detects spam SMS messages in real time — built from scratch using PyTorch and deployed with Streamlit.

## 🚀 Live Demo
[Open App](https://samiyatanveer-spamdetectorapp.streamlit.app)

## 🛠️ Built With
- **PyTorch** — neural network classifier (3000 → 16 → 1)
- **TF-IDF** — converts raw text into numeric feature vectors
- **Streamlit** — interactive web interface
- **SMS Spam Collection Dataset** — 5,572 labelled messages

## ✨ Features
- Real-time spam detection on any message you type
- Color-coded confidence gauge (green / orange / red)
- Top spam words highlighted per message
- Session message history with clear option
- Dark themed UI

## 📊 Model Performance
| Metric | Score |
|--------|-------|
| Test Accuracy | 98.4% |
| Ham Precision | 98% |
| Spam Precision | 99% |
| Spam Recall | 89% |

## 📁 Project Structure
```
SPAMDETECTORAPP/
├── SPAMDETECTOR.py       # Streamlit app + model
├── SMSSpamCollection     # Dataset
├── requirements.txt      # Dependencies
└── README.md
```

## ⚙️ How to Run Locally
```bash
pip install -r requirements.txt
streamlit run SPAMDETECTOR.py
```

## 🧠 How It Works
1. Each SMS message is vectorized using TF-IDF (top 3000 words)
2. The vector is fed into a small PyTorch neural network
3. The network outputs a spam probability (0 to 1)
4. Messages above 50% probability are flagged as spam

## 👩‍💻 Author
**Samiya Tanveer**
- GitHub: [github.com/samiyatanveer](https://github.com/samiyatanveer)
- Undergraduate, Business & Information Technology — IBIT, University of Punjab
