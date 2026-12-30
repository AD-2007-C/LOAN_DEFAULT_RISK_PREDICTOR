# 🏦 Loan Default Risk Predictor

An end-to-end **machine learning application** that estimates the probability of loan default and explains the factors influencing each prediction. The project combines an **XGBoost classification model**, a **FastAPI backend**, and an interactive **Streamlit frontend** to demonstrate how a machine learning model can be developed, deployed, and exposed through a usable application.

[**🚀 Live Demo**](https://loandefaultriskpredictor-hdl75ofdxggtywdj2ghnxm.streamlit.app/) · [**📘 API Documentation**](https://loan-default-risk-predictor-withdocker.onrender.com/docs) · [**💻 GitHub Repository**](https://github.com/AD-2007-C/LOAN_DEFAULT_RISK_PREDICTOR)

**Tech Stack:** Python · Pandas · NumPy · scikit-learn · XGBoost · SHAP · FastAPI · Streamlit · Plotly · Docker · Render

> **Note:** This is an educational machine learning project, not a production credit-scoring system. Predictions should not be used to make actual lending decisions.

---

## 📌 Project Overview

Loan default prediction is a binary classification problem in which the objective is to estimate whether a borrower is likely to default on a loan. However, building a useful prediction system involves more than simply training a classifier. It requires careful data preparation, feature engineering, evaluation, threshold selection, and a way to interpret individual predictions.

This project addresses that workflow by taking a loan application as input and returning a **predicted default probability**, a corresponding risk decision, and an explanation of the features that contributed most to the prediction.

The application is deployed as two connected services: a Streamlit frontend that handles user interaction and a FastAPI backend that performs inference using the trained model.

## 🏗️ System Architecture

The application follows a simple separation of responsibilities. The **Streamlit frontend** collects borrower information and sends it to the backend through an HTTP request. The **FastAPI service** validates the input, loads the trained machine learning pipeline, generates a default probability, applies the selected decision threshold, and returns the prediction along with SHAP-based explanations.

This separation keeps the model-serving logic independent of the user interface and makes the backend accessible through a documented API.

🧠 Machine Learning Approach

The project uses **XGBoost**, a gradient-boosted decision tree algorithm, for binary classification. It was selected as the final deployed model after experimentation with multiple classification approaches.

The modelling workflow includes data preprocessing, feature transformation, model training, and evaluation. The preprocessing and model steps are packaged together into a single pipeline, ensuring that incoming application data undergoes the same transformations used during training.

An important part of the modelling process was investigating missing-value patterns in the original dataset. Some missing fields were strongly associated with the target variable, creating the possibility that the model could learn data-recording patterns rather than meaningful borrower risk. To reduce this concern, the final model was trained on a more restricted set of complete application records.

## ⚙️ Feature Engineering

In addition to the original application variables, the project uses engineered financial ratios to provide the model with additional information about a borrower's repayment burden and loan size relative to income.

These features are intended to capture relationships between financial variables rather than relying exclusively on their raw values. Feature engineering is performed consistently as part of the backend prediction pipeline, so the same calculations are applied during inference.

## 🔍 Model Explainability with SHAP

A prediction probability alone does not explain why an application received a particular risk assessment. To make individual predictions more interpretable, the application uses **SHAP (SHapley Additive exPlanations)** to estimate how different input features contribute to the model's output.

The frontend presents the most influential factors in an interactive Plotly visualisation. Features that push the prediction towards a higher default risk are distinguished from those that push it towards a lower risk. Categorical feature contributions are grouped back into their original feature names where applicable.

This provides a more informative result than displaying a probability alone: users can inspect not only the predicted risk but also the factors that influenced it.

## 🚀 Deployment

The application is deployed using separate frontend and backend services. The **FastAPI backend is containerised with Docker and hosted on Render**, while the **Streamlit frontend is hosted on Streamlit Community Cloud**. The frontend communicates with the deployed API through an environment-configured backend URL.

This setup demonstrates the complete path from a trained machine learning pipeline to a remotely accessible application.

---

*The remaining sections should follow the same visual style: concise paragraphs for explanations, compact tables for evaluation metrics and API endpoints, and code blocks only for commands or examples. Avoid turning every individual detail into its own heading.*
