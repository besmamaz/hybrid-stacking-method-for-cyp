from flask import Flask, render_template, request
import joblib
import torch
import torch.nn as nn
import numpy as np
from preprocess import preprocess_input  # Your custom preprocessing function

# Define CNN model 
class CNNRegressor(nn.Module):
    def __init__(self, input_dim):
        super(CNNRegressor, self).__init__()
        self.conv1 = nn.Conv1d(1, 80, kernel_size=4)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(80, 224)
        self.output = nn.Linear(224, 1)  # Final output layer

    def forward(self, x):
        x = torch.relu(self.conv1(x))     # [batch, 80, features]
        x = self.pool(x).squeeze(2)       # [batch, 80]
        x = torch.relu(self.fc(x))        # [batch, 224]
        x = self.output(x)                # [batch, 1]
        return x



# Define DNN model
class DNNRegressor(nn.Module):
    def __init__(self, input_dim):
        super(DNNRegressor, self).__init__()
        self.fc1 = nn.Linear(input_dim, 122)
        self.fc2 = nn.Linear(122, 57)
        self.output = nn.Linear(57, 1)  # <-- must match saved model

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.output(x)
        return x

    
#  Load CNN and DNN 
input_dim = 11
dnn_model = DNNRegressor(input_dim)
dnn_model.load_state_dict(torch.load("model/dnn_model.pth"))
dnn_model.eval()

cnn_model = CNNRegressor(input_dim)
cnn_model.load_state_dict(torch.load("model/cnn_model.pth"))
cnn_model.eval()

# Initialize Flask app 
app = Flask(__name__)

# Load ML models that don’t need input_dim
meta_model = joblib.load("model/meta_model.pkl")
mlp_model = joblib.load("model/mlp_model.pkl")
xgb_model = joblib.load("model/xgb_model.pkl")
rf_model = joblib.load("model/rf_model.pkl")
gb_model = joblib.load("model/gb_model.pkl")
scaler_y = joblib.load("model/target_scaler.pkl")  # For inverse transform


@app.route('/')
def index():
    return render_template('Index.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    #  Step 1: Collect input from form 
    input_data = {
        'State_Name': request.form['State_Name'],
        'Season': request.form['Season'],
        'Crop': request.form['Crop'],
        'N': float(request.form['N']),
        'P': float(request.form['P']),
        'K': float(request.form['K']),
        'ph': float(request.form['ph']),
        'rainfall': float(request.form['rainfall']),
        'temperature': float(request.form['temperature']),
        'Area_in_hectares': float(request.form['Area_in_hectares']),
        'Humidity_calculated': float(request.form['Humidity_calculated'])
    }

    #  Step 2: Preprocess input 
    X_input = preprocess_input(input_data)
    X_tensor_dnn = torch.tensor(X_input.values, dtype=torch.float32)       # Shape: [1, features]
    X_tensor_cnn = X_tensor_dnn.unsqueeze(1)     # for CNN: [1, 1, input_dim]

    
    #  Step 4: Predict with base models 
    def predict_pytorch(model, x_tensor):
        with torch.no_grad():
            return model(x_tensor).item()


    models = {
        'rf': rf_model,
        'xgb': xgb_model,
        'gb': gb_model,
        'mlp': mlp_model,
        'dnn': dnn_model,
        'cnn': cnn_model
    }

    base_preds = []
    for name, model in models.items():
        if name == 'dnn':
            pred = predict_pytorch(dnn_model, X_tensor_dnn)
            pred = scaler_y.inverse_transform([[pred]])[0][0]
        elif name == 'cnn':
            pred = predict_pytorch(cnn_model, X_tensor_cnn)
            pred = scaler_y.inverse_transform([[pred]])[0][0]
        else:
            pred = model.predict(X_input)[0]
        base_preds.append(pred)

    #  Step 5: Predict with meta-model 
    stacked_input = np.array(base_preds).reshape(1, -1)
    final_pred = meta_model.predict(stacked_input)[0]

    #  Step 6: Render the result 
    return render_template('Index.html',
                        prediction_text=f"Predicted Yield: {final_pred:.2f} tons/ha",
                        predicted_yield=final_pred,
                        area_input=input_data['Area_in_hectares'])


if __name__ == "__main__":
    app.run(debug=True)