# 🧠 Smart Resume Classifier (AI Hackathon)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange)
![Status](https://img.shields.io/badge/Status-Completed-green)

## 📌 Overview
This project is an **Unsupervised Machine Learning** application developed for the **AI Hackathon**. It solves the problem of manually sorting hundreds of unlabelled resumes by automatically grouping them into job categories (Data Scientist, Web Developer, HR, etc.) based on their textual content.

The system uses **TF-IDF** for text vectorization and **K-Means Clustering** to group similar resumes without any pre-existing labels.

## 📂 Repository Structure
```text
├── aihackathon.py               # Main Python script (ML Pipeline)
├── resume_dataset.csv           # Input dataset (Raw Resumes)
├── clustered_resumes_output.csv # Output file (Generated after running)
└── README.md                    # Project Documentation
