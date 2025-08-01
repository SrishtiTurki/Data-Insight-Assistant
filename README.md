# 📊 Data Insight Assistant
---

First, I designed it for one dataset; then, I decided to create an upload system, resulting in two preprocessing files. One is general and the other is specific.

## 🧠 Overview

This tool automatically analyses any uploaded CSV file, providing users with a comprehensive visual overview through descriptive statistics and intuitive graphs. It’s built using Python, LLMs, and Streamlit.

---

## ⚙️ Features

- 📁 Upload any `.csv` file
- 📈 Auto-generated visualisations:
  - Histograms
  - Bar charts
  - Correlation heatmaps
  - Missing value matrix
- 🧪 Data insights using `matplotlib` and `seaborn`
- 🔐 API support (stored in `.env`)
- 💻 Streamlit-based UI


## 🛠️ Tech Stack
- Python
- Streamlit
- Pandas
- Seaborn
- Matplotlib
- dotenv

## Create an environemnt
python -m venv chatbot_env
chatbot_env\Scripts\activate 

## Libraries 
Here’s a list of Python libraries and tools used in this project:

| Library        | Purpose                                                    |
|----------------|------------------------------------------------------------|
| `streamlit`    | Web app interface for visualizing and uploading CSV files |
| `pandas`       | Data manipulation and analysis                             |
| `matplotlib`   | Creating static, animated, and interactive plots           |
| `seaborn`      | Statistical data visualization on top of matplotlib        |
| `python-dotenv`| Load environment variables from a `.env` file              |
| `os`           | Accessing environment variables and file handling          |
| `base64`       | (Optional) Encoding/decoding file downloads if needed      |
| `io`           | In-memory file stream (if using CSV-to-download feature)   |
| `numpy`        | Numerical operations and handling missing values           |


## 📷 Sample Output
<img width="1920" height="1080" alt="Screenshot 2025-08-02 002407" src="https://github.com/user-attachments/assets/a319cd07-ff52-4686-8318-c8c65f24ac09" />








---

## 🗂️ Folder Structure

