# Heart Disease Prediction & Clinical Classification ❤️🩺

## 📌 Overview
Cardiovascular diseases are a leading cause of mortality globally. This project implements a comprehensive Machine Learning pipeline to predict the presence of heart disease in patients based on clinical attributes. By leveraging data science techniques, this classification model serves as a predictive tool to assist in early medical diagnosis and decision-making.

## 📂 Repository Structure
* **`heart_project_solution.py`**: The core Python script containing the entire workflow, including Exploratory Data Analysis (EDA), data preprocessing, model training, and performance evaluation.
* **`output_315270728.csv`**: The exported dataset containing the final model predictions and classification results.
* **`explanation_315270728.txt`**: A detailed analytical report explaining the methodology, model selection, hyperparameter tuning, and interpretation of the results.
* **`Project Classification_final.pdf`**: The official project guidelines, requirements, and academic specifications.

## 🛠️ Technologies & Libraries Used
* **Language:** Python 3.x
* **Data Manipulation:** `pandas`, `numpy`
* **Data Visualization:** `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn` (Logistic Regression, K-Nearest Neighbors, Random Forest, etc.)

## 📊 Methodology

### 1. Exploratory Data Analysis (EDA)
* Analyzed the distribution of 13 clinical features (e.g., age, cholesterol, maximum heart rate, chest pain type).
* Visualized correlations between variables using heatmaps to identify primary predictors of heart disease.
* Handled missing values and identified outliers to ensure data integrity.

### 2. Data Preprocessing
* **Feature Scaling:** Applied normalization/standardization to ensure uniform scaling across continuous variables.
* **Categorical Encoding:** Converted non-numeric clinical features into machine-readable formats.
* **Train/Test Split:** Divided the dataset to ensure unbiased model evaluation.

### 3. Modeling & Evaluation
Multiple classification algorithms were trained and compared:
* **Logistic Regression:** Used as a strong, interpretable baseline model.
* **K-Nearest Neighbors (KNN):** Tuned for the optimal number of neighbors ($K$).
* **Random Forest Classifier:** Utilized for its robustness against overfitting and ability to capture complex, non-linear relationships.

*Evaluation Metrics included:* Accuracy, Precision, Recall, F1-Score, and ROC-AUC. High emphasis was placed on **Recall** to minimize false negatives, which is critical in medical diagnostics.

## 🚀 How to Run the Project

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd <repository-folder>
Install the required dependencies:
Ensure you have Python installed, then run:

Bash
pip install pandas numpy scikit-learn matplotlib seaborn
Execute the main script:

Bash
python heart_project_solution.py
Review Outputs:
Check the generated output_315270728.csv for the prediction results and refer to explanation_315270728.txt for the analytical breakdown.