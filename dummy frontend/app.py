import joblib
import pandas as pd
from flask import Flask, request, render_template_string, jsonify
import json
import numpy as np

# Load the trained model pipeline
try:
    model_pipeline = joblib.load('attrition_model_pipeline.pkl')
except FileNotFoundError:
    model_pipeline = None
    print("Warning: attrition_model_pipeline.pkl not found. The app will not be able to make predictions.")
except Exception as e:
    model_pipeline = None
    print(f"Error loading model: {e}")

app = Flask(__name__)

# The HTML template for the web form
HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no">
    <title>Employee Attrition Predictor</title>
    <style>
      body {
        font-family: 'Arial', sans-serif;
        background-color: #f4f7f9;
        color: #333;
        line-height: 1.6;
        padding: 20px;
      }
      .container {
        max-width: 800px;
        margin: 0 auto;
        background: #fff;
        padding: 30px;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
      }
      h1 {
        text-align: center;
        color: #0056b3;
      }
      form {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 20px;
      }
      .form-group {
        display: flex;
        flex-direction: column;
      }
      label {
        font-weight: bold;
        margin-bottom: 5px;
      }
      input[type="number"], input[type="text"], select {
        padding: 10px;
        border: 1px solid #ccc;
        border-radius: 4px;
        font-size: 16px;
      }
      input[type="submit"] {
        grid-column: 1 / 3;
        background-color: #007bff;
        color: #fff;
        border: none;
        padding: 15px;
        font-size: 18px;
        border-radius: 4px;
        cursor: pointer;
        transition: background-color 0.3s;
      }
      input[type="submit"]:hover {
        background-color: #0056b3;
      }
      .results {
        margin-top: 30px;
        padding: 20px;
        border: 2px solid #0056b3;
        border-radius: 8px;
        background: #e9f5ff;
        text-align: center;
        font-size: 20px;
        font-weight: bold;
      }
      .error {
        color: #d9534f;
        font-weight: bold;
        text-align: center;
      }
      #predictionResult {
        font-size: 24px;
        color: #0056b3;
      }
    </style>
  </head>
  <body>
    <div class="container">
      <h1>Employee Attrition Predictor</h1>
      <form id="predictionForm">
        <!-- Numerical Inputs -->
        <div class="form-group">
          <label for="Age">Age:</label>
          <input type="number" id="Age" name="Age" required>
        </div>
        <div class="form-group">
          <label for="DailyRate">Daily Rate:</label>
          <input type="number" id="DailyRate" name="DailyRate" required>
        </div>
        <div class="form-group">
          <label for="DistanceFromHome">Distance From Home:</label>
          <input type="number" id="DistanceFromHome" name="DistanceFromHome" required>
        </div>
        <div class="form-group">
          <label for="Education">Education (1-5):</label>
          <input type="number" id="Education" name="Education" min="1" max="5" required>
        </div>
        <div class="form-group">
          <label for="JobInvolvement">Job Involvement (1-4):</label>
          <input type="number" id="JobInvolvement" name="JobInvolvement" min="1" max="4" required>
        </div>
        <div class="form-group">
          <label for="JobLevel">Job Level (1-5):</label>
          <input type="number" id="JobLevel" name="JobLevel" min="1" max="5" required>
        </div>
        <div class="form-group">
          <label for="JobSatisfaction">Job Satisfaction (1-4):</label>
          <input type="number" id="JobSatisfaction" name="JobSatisfaction" min="1" max="4" required>
        </div>
        <div class="form-group">
          <label for="MonthlyIncome">Monthly Income:</label>
          <input type="number" id="MonthlyIncome" name="MonthlyIncome" required>
        </div>
        <div class="form-group">
          <label for="MonthlyRate">Monthly Rate:</label>
          <input type="number" id="MonthlyRate" name="MonthlyRate" required>
        </div>
        <div class="form-group">
          <label for="NumCompaniesWorked">Number of Companies Worked:</label>
          <input type="number" id="NumCompaniesWorked" name="NumCompaniesWorked" required>
        </div>
        <div class="form-group">
          <label for="PercentSalaryHike">Percent Salary Hike:</label>
          <input type="number" id="PercentSalaryHike" name="PercentSalaryHike" required>
        </div>
        <div class="form-group">
          <label for="PerformanceRating">Performance Rating (1-4):</label>
          <input type="number" id="PerformanceRating" name="PerformanceRating" min="1" max="4" required>
        </div>
        <div class="form-group">
          <label for="RelationshipSatisfaction">Relationship Satisfaction (1-4):</label>
          <input type="number" id="RelationshipSatisfaction" name="RelationshipSatisfaction" min="1" max="4" required>
        </div>
        <div class="form-group">
          <label for="StockOptionLevel">Stock Option Level (0-3):</label>
          <input type="number" id="StockOptionLevel" name="StockOptionLevel" min="0" max="3" required>
        </div>
        <div class="form-group">
          <label for="TotalWorkingYears">Total Working Years:</label>
          <input type="number" id="TotalWorkingYears" name="TotalWorkingYears" required>
        </div>
        <div class="form-group">
          <label for="TrainingTimesLastYear">Training Times Last Year:</label>
          <input type="number" id="TrainingTimesLastYear" name="TrainingTimesLastYear" required>
        </div>
        <div class="form-group">
          <label for="WorkLifeBalance">Work Life Balance (1-4):</label>
          <input type="number" id="WorkLifeBalance" name="WorkLifeBalance" min="1" max="4" required>
        </div>
        <div class="form-group">
          <label for="YearsAtCompany">Years At Company:</label>
          <input type="number" id="YearsAtCompany" name="YearsAtCompany" required>
        </div>
        <div class="form-group">
          <label for="YearsInCurrentRole">Years In Current Role:</label>
          <input type="number" id="YearsInCurrentRole" name="YearsInCurrentRole" required>
        </div>
        <div class="form-group">
          <label for="YearsSinceLastPromotion">Years Since Last Promotion:</label>
          <input type="number" id="YearsSinceLastPromotion" name="YearsSinceLastPromotion" required>
        </div>
        <div class="form-group">
          <label for="YearsWithCurrManager">Years With Current Manager:</label>
          <input type="number" id="YearsWithCurrManager" name="YearsWithCurrManager" required>
        </div>
        <div class="form-group">
          <label for="EnvironmentSatisfaction">Environment Satisfaction (1-4):</label>
          <input type="number" id="EnvironmentSatisfaction" name="EnvironmentSatisfaction" min="1" max="4" required>
        </div>
        <div class="form-group">
          <label for="HourlyRate">Hourly Rate:</label>
          <input type="number" id="HourlyRate" name="HourlyRate" required>
        </div>
        
        <!-- Categorical Inputs -->
        <div class="form-group">
          <label for="BusinessTravel">Business Travel:</label>
          <select id="BusinessTravel" name="BusinessTravel" required>
            <option value="Non-Travel">Non-Travel</option>
            <option value="Travel_Rarely">Travel_Rarely</option>
            <option value="Travel_Frequently">Travel_Frequently</option>
          </select>
        </div>
        <div class="form-group">
          <label for="Department">Department:</label>
          <select id="Department" name="Department" required>
            <option value="Sales">Sales</option>
            <option value="Research & Development">Research & Development</option>
            <option value="Human Resources">Human Resources</option>
          </select>
        </div>
        <div class="form-group">
          <label for="EducationField">Education Field:</label>
          <select id="EducationField" name="EducationField" required>
            <option value="Life Sciences">Life Sciences</option>
            <option value="Medical">Medical</option>
            <option value="Marketing">Marketing</option>
            <option value="Technical Degree">Technical Degree</option>
            <option value="Human Resources">Human Resources</option>
            <option value="Other">Other</option>
          </select>
        </div>
        <div class="form-group">
          <label for="Gender">Gender:</label>
          <select id="Gender" name="Gender" required>
            <option value="Male">Male</option>
            <option value="Female">Female</option>
          </select>
        </div>
        <div class="form-group">
          <label for="JobRole">Job Role:</label>
          <select id="JobRole" name="JobRole" required>
            <option value="Sales Executive">Sales Executive</option>
            <option value="Research Scientist">Research Scientist</option>
            <option value="Laboratory Technician">Laboratory Technician</option>
            <option value="Manufacturing Director">Manufacturing Director</option>
            <option value="Healthcare Representative">Healthcare Representative</option>
            <option value="Manager">Manager</option>
            <option value="Sales Representative">Sales Representative</option>
            <option value="Research Director">Research Director</option>
            <option value="Human Resources">Human Resources</option>
          </select>
        </div>
        <div class="form-group">
          <label for="MaritalStatus">Marital Status:</label>
          <select id="MaritalStatus" name="MaritalStatus" required>
            <option value="Single">Single</option>
            <option value="Married">Married</option>
            <option value="Divorced">Divorced</option>
          </select>
        </div>
        <div class="form-group">
          <label for="OverTime">Over Time:</label>
          <select id="OverTime" name="OverTime" required>
            <option value="Yes">Yes</option>
            <option value="No">No</option>
          </select>
        </div>
        <input type="submit" value="Predict Attrition Risk">
      </form>
      <div id="results" class="results" style="display:none;">
        <p>The predicted Attrition Probability is:</p>
        <p id="predictionResult"></p>
        <p id="classificationResult"></p>
      </div>
    </div>
    <script>
      document.getElementById('predictionForm').addEventListener('submit', async function(event) {
        event.preventDefault();
        const form = event.target;
        const formData = new FormData(form);
        const data = {};
        formData.forEach((value, key) => {
          data[key] = value;
          // Convert numerical inputs to numbers, as the notebook handles this.
          // Note that we don't have EmployeeNumber or StandardHours since they were dropped.
          if (!isNaN(data[key]) && key !== 'BusinessTravel' && key !== 'Department' && key !== 'EducationField' && key !== 'Gender' && key !== 'JobRole' && key !== 'MaritalStatus' && key !== 'OverTime') {
            data[key] = Number(data[key]);
          }
        });

        const response = await fetch('/predict', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json'
          },
          body: JSON.stringify(data)
        });

        const result = await response.json();
        const resultsDiv = document.getElementById('results');
        const predictionResultP = document.getElementById('predictionResult');
        const classificationResultP = document.getElementById('classificationResult');
        
        if (result.error) {
            resultsDiv.style.display = 'block';
            predictionResultP.textContent = 'Error: ' + result.error;
            predictionResultP.style.color = '#d9534f';
            classificationResultP.textContent = '';
        } else {
            resultsDiv.style.display = 'block';
            const probability = result.probability.toFixed(4);
            const classification = result.prediction === 1 ? "Likely to Attrit (Yes)" : "Unlikely to Attrit (No)";
            predictionResultP.textContent = `${probability}`;
            classificationResultP.textContent = `Classification: ${classification}`;
            predictionResultP.style.color = result.prediction === 1 ? '#d9534f' : '#5cb85c';
        }
      });
    </script>
  </body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    if model_pipeline is None:
        return jsonify({'error': 'Model not loaded. Please check the server logs.'})

    try:
        # Get the input data from the request
        data = request.json
        
        # Manually create the additional features from the notebook's feature engineering function
        df = pd.DataFrame([data])
        
        # Define bins and labels for AgeGroup based on notebook's logic
        age_bins = [18, 30, 40, 50, 100]
        age_labels = ['Young', 'Middle', 'Senior', 'Elder']
        df['AgeGroup'] = pd.cut(df['Age'], bins=age_bins, labels=age_labels, right=False)

        # Define bins and labels for IncomeLevel based on notebook's quartile analysis
        income_bins = [0, 2909, 4700, 7700, np.inf] # Use np.inf for the upper bound
        income_labels = ['Low', 'Medium', 'High', 'VeryHigh']
        df['IncomeLevel'] = pd.cut(df['MonthlyIncome'], bins=income_bins, labels=income_labels, right=False)

        df['CompanyTenureRatio'] = df['YearsAtCompany'] / (df['TotalWorkingYears'] + 1)
        df['RoleTenureRatio'] = df['YearsInCurrentRole'] / (df['YearsAtCompany'] + 1)
        df['PromotionFrequency'] = df['YearsSinceLastPromotion'] / (df['YearsAtCompany'] + 1)
        df['IncomePerYear'] = df['MonthlyIncome'] / (df['YearsAtCompany'] + 1)
        df['SatisfactionScore'] = (df['JobSatisfaction'] + df['RelationshipSatisfaction'] + df['EnvironmentSatisfaction']) / 3
        df['WorkLifeBalance_Poor'] = (df['WorkLifeBalance'] <= 2).astype(int)
        df['HighPerformer'] = (df['PerformanceRating'] >= 3).astype(int)
        df['FrequentTraveler'] = (df['BusinessTravel'] == 'Travel_Frequently').astype(int)
        df['LongCommute'] = (df['DistanceFromHome'] > 7).astype(int) 
        df['StagnantCareer'] = ((df['YearsSinceLastPromotion'] > 3) & (df['YearsInCurrentRole'] > 3)).astype(int)
        df['NewEmployee'] = (df['YearsAtCompany'] <= 2).astype(int)
        df['VeteranEmployee'] = (df['YearsAtCompany'] >= 10).astype(int)
        df['EducationJobFit'] = df['Education'] * df['JobLevel']
        df['OverQualified'] = ((df['Education'] >= 4) & (df['JobLevel'] <= 2)).astype(int)
        
        # Make the prediction
        prediction = model_pipeline.predict(df)[0]
        probability = model_pipeline.predict_proba(df)[:, 1][0]
        
        return jsonify({
            'prediction': int(prediction),
            'probability': float(probability)
        })
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
