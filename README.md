# 🤖 AI Data Science Copilot

An end-to-end **Agentic AI Data Science Assistant** built using **Google ADK (Agent Development Kit)**, **FastMCP**, **Streamlit**, and **Scikit-learn**.

This project automates the complete machine learning workflow—from dataset exploration to model training and executive report generation—using a multi-agent architecture.

---

# 🚀 Features

* 📂 Upload any CSV dataset
* 📊 Automatic Exploratory Data Analysis (EDA)
* 📈 Dataset statistics and visualization
* 🤖 Automatic Classification/Regression task detection
* 🧠 Baseline Machine Learning model training
* 📋 AI-generated model evaluation summary
* 📝 Executive report generation in Markdown
* 🌐 Interactive Streamlit web application
* 🔌 FastMCP server integration
* 🤝 Multi-Agent workflow powered by Google ADK

---

# 🏗️ Project Architecture

```
                    User
                      │
                      ▼
              Streamlit Frontend
                      │
                      ▼
                FastMCP Server
                      │
      ┌───────────────┼───────────────┐
      ▼               ▼               ▼
 Planner Agent    EDA Agent      Model Agent
      │                               │
      └───────────────┬───────────────┘
                      ▼
               Report Agent
                      │
                      ▼
          Executive Summary Report
```

---

# 📁 Project Structure

```
AI Data Science Copilot
│
├── agents/
│   ├── planner_agent.py
│   ├── eda_agent.py
│   ├── model_agent.py
│   └── report_agent.py
│
├── config/
│   └── config.py
│
├── data/
│
├── mcp_server/
│   ├── __init__.py
│   └── server.py
│
├── reports/
│
├── streamlit/
│   └── app.py
│
├── utils/
│
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

# ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/ai-data-science-copilot.git

cd ai-data-science-copilot
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment:

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 🔑 Environment Variables

Create a `.env` file in the project root.

Example:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

> Never upload your real `.env` file to GitHub.

---

# ▶️ Running the Application

Run the Streamlit application:

```bash
streamlit run streamlit/app.py
```

---

# 📊 Workflow

1. Upload a CSV dataset.
2. Explore dataset statistics.
3. Perform automated EDA.
4. Select the target column.
5. Train the baseline Machine Learning model.
6. Evaluate model performance.
7. Generate an executive summary report.
8. Download the report.

---

# 📈 Generated Outputs

The application generates:

* Executive Summary Report (`.md`)
* Histograms
* Boxplots
* Dataset Statistics
* Model Evaluation Metrics

Generated reports are stored inside:

```
reports/
```

---

# 🛠️ Technologies Used

* Python
* Google ADK
* FastMCP
* Streamlit
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* python-dotenv

---

# 📸 Screenshots

You can add screenshots here after deployment.

Example:

* Home Page
* Dataset Upload
* EDA Results
* Model Performance
* Generated Report

---

# 📌 Future Improvements

* Correlation Heatmap
* Confusion Matrix
* ROC Curve
* Feature Importance Visualization
* Hyperparameter Tuning
* Multiple Model Comparison
* SHAP Explainability
* Model Download
* Deployment on Streamlit Community Cloud

---

# 👨‍💻 Author

**Bunty Saini**

Agentic AI • Data Science • Machine Learning • Python

---

# ⭐ Acknowledgements

This project was developed as part of the **Kaggle Agentic AI Capstone**, demonstrating how a multi-agent system can automate essential data science tasks using Google ADK and FastMCP.
