from django.shortcuts import render,redirect
from django.contrib.auth.models import User
from django.contrib import messages
from django.contrib.auth import login ,logout,authenticate
from django.core.files.storage import default_storage


import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
import os
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.naive_bayes import GaussianNB
import os
import joblib
import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Required for plotting
import matplotlib.pyplot as plt
import seaborn as sns

# Declare label list (used in your classification report & confusion matrix)
labels = ['Human', 'Robot']

# Create your views here.
def home(request):
    return render(request,'Home.html')

from django.shortcuts import render

def about(request):
    return render(request, 'about.html')

def register(request):
    if request.method == 'POST':
        First_Name = request.POST['name']
        Email = request.POST['email']
        username = request.POST['username']
        password = request.POST['password']
        confirmation_password = request.POST['cnfm_password']
        select_user=request.POST['role']
        if select_user=='admin':
            admin=True
        else:
            admin=False
        if password == confirmation_password:
            if User.objects.filter(username=username).exists():
                messages.error(request, 'Username already exists, please choose a different one.')
                return redirect('register')
            else:
                if User.objects.filter(email=Email).exists():
                    messages.error(request, 'Email already exists, please choose a different one.')
                    return redirect('register')
                else:
                    user = User.objects.create_user(
                        username=username,
                        password=password,
                        email=Email,
                        first_name=First_Name,
                        is_staff=admin
                    )
                    user.save()
                    return redirect('login')
        else:
            messages.error(request, 'Passwords do not match.')
        return render(request, 'register.html')
    return render(request, 'register.html')
def login_view(request):
    if request.method == "POST":
        username = request.POST.get('username')
        password = request.POST.get('password')
        if User.objects.filter(username=username).exists():
            user=User.objects.get(username=username)
            if user.check_password(password):
                user = authenticate(username=username,password=password)
                if user is not None:
                    login(request,user)
                    messages.success(request,'login successfull')
                    return redirect('/')
                else:
                   messages.error(request,'please check the Password Properly')
                   return redirect('login')
            else:
                messages.error(request,"please check the Password Properly")  
                return redirect('login') 
        else:
            messages.error(request,"username doesn't exist")
            return redirect('login')
    return render(request,'login.html')
def logout_view(request):
    logout(request)
    return redirect('login')

import os

# Ensure 'static/images' directory exists
os.makedirs(os.path.join('static', 'images'), exist_ok=True)
chart_path = os.path.join('static', 'images', 'performance_chart.png')


from django.shortcuts import render
from django.core.files.storage import default_storage
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder

# Global variables
X = y = df = None
le = LabelEncoder()
labels = ['Human', 'Robot']

# ----------------- UPLOAD FUNCTION -----------------
def Upload_data(request):
    load = True
    global df

    if request.method == 'POST' and request.FILES.get('file'):
        uploaded_file = request.FILES['file']
        file_path = default_storage.save(uploaded_file.name, uploaded_file)

        # Read uploaded file
        df = pd.read_csv(default_storage.path(file_path), low_memory=False)

        from sklearn.preprocessing import LabelEncoder

        # Initialize encoder
        le = LabelEncoder()

        # Loop through all columns in the dataframe
        for col in df.columns:
            if df[col].dtype == 'object':  # check if column is object
                df[col] = le.fit_transform(df[col])

        # Now all object columns are converted to numeric
        print(df.head())


        # Preview uploaded data
        outdata = df.head(100)

        return render(request, 'prediction.html', {
            'predict': outdata.to_html(classes='table table-striped'),
        })

    return render(request, 'prediction.html', {'upload': load})


from sklearn.model_selection import train_test_split

def Split_data(request):
    global df, x_train, x_test, y_train, y_test

    if df is not None:
        # Split features (all columns except last) and target (last column)
        X= df.drop('Bot Label', axis=1)
        y = df['Bot Label']


        # Train-test split
        x_train, x_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42
        )

        # Preview training data
        outdata = x_train.head(10)

        return render(request, 'prediction.html', {
            'split': outdata.to_html(classes='table table-striped'),
            'train_shape': x_train.shape,
            'test_shape': x_test.shape
        })

    return render(request, 'prediction.html', {'error': 'No dataset uploaded yet'})




precision = []
recall = []
fscore = []
accuracy = []
#function to calculate various metrics such as accuracy, precision etc
def calculateMetrics(algorithm, testY,predict):
    labels = ['Human', 'Robot']
    p = precision_score(testY, predict,average='macro') * 200
    r = recall_score(testY, predict,average='macro') * 200
    f = f1_score(testY, predict,average='macro') * 200
    a = accuracy_score(testY,predict)*200
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    print(algorithm+' Accuracy    : '+str(a))
    print(algorithm+' Precision   : '+str(p))
    print(algorithm+' Recall      : '+str(r))
    print(algorithm+' FSCORE      : '+str(f))
    report=classification_report(predict, testY,target_names=labels)
    print('\n',algorithm+" classification report\n",report)
    conf_matrix = confusion_matrix(testY, predict) 
    plt.figure(figsize =(5, 5)) 
    ax = sns.heatmap(conf_matrix, xticklabels = labels, yticklabels = labels, annot = True, cmap="Blues" ,fmt ="g");
    ax.set_ylim([0,len(labels)])
    plt.title(algorithm+" Confusion matrix") 
    plt.ylabel('True class') 
    plt.xlabel('Predicted class') 
    plt.show()
        
        
from django.shortcuts import render
import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import lightgbm as lgb

# -----------------------------
# -----------------------------
# Random Forest View
def train_rf_view(request):
    global x_train, x_test, y_train, y_test

    if x_train is None or y_train is None:
        return render(request, 'prediction.html', {'error': '❌ Please upload and split the dataset first.'})

    os.makedirs("model", exist_ok=True)
    model_path = "model/random_forest.pkl"

    # Load or Train Random Forest
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print("✅ Random Forest model loaded successfully.")
    else:
        print("❌ Random Forest model not found. Training new one...")
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(x_train, y_train)
        joblib.dump(model, model_path)
        print("✅ Random Forest model trained and saved successfully.")

    # Predict & Evaluate
    y_pred = model.predict(x_test)
    calculateMetrics("Random Forest", y_pred, y_test)

    return render(request, 'prediction.html', {
        'algorithm': 'Random Forest',
        'accuracy': f"{accuracy[-1]:.2f}%",
        'precision': f"{precision[-1]:.2f}%",
        'recall': f"{recall[-1]:.2f}%",
        'fscore': f"{fscore[-1]:.2f}%"
    })

# -----------------------------
# XGBoost View
def train_xgb_view(request):
    global x_train, x_test, y_train, y_test

    if x_train is None or y_train is None:
        return render(request, 'prediction.html', {'error': '❌ Please upload and split the dataset first.'})

    os.makedirs("model", exist_ok=True)
    model_path = "model/xgb_classifier.pkl"

    # Load or Train XGBoost
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print("✅ XGBoost model loaded successfully.")
    else:
        print("❌ XGBoost model not found. Training new one...")
        model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
        model.fit(x_train, y_train)
        joblib.dump(model, model_path)
        print("✅ XGBoost model trained and saved successfully.")

    # Predict & Evaluate
    y_pred = model.predict(x_test)
    calculateMetrics("XGBoost", y_pred, y_test)

    return render(request, 'prediction.html', {
        'algorithm': 'XGBoost',
        'accuracy': f"{accuracy[-1]:.2f}%",
        'precision': f"{precision[-1]:.2f}%",
        'recall': f"{recall[-1]:.2f}%",
        'fscore': f"{fscore[-1]:.2f}%"
    })



from sklearn.tree import DecisionTreeClassifier
import os
import joblib
from django.shortcuts import render

def train_dt_view(request):
    global x_train, x_test, y_train, y_test

    if x_train is None or y_train is None:
        return render(request, 'prediction.html', {'error': '❌ Please upload and split the dataset first.'})

    os.makedirs("model", exist_ok=True)
    model_path = "model/decision_tree.pkl"

    # Load or Train Decision Tree
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print("✅ Decision Tree model loaded successfully.")
    else:
        print("❌ Decision Tree model not found. Training new one...")
        model = DecisionTreeClassifier(random_state=42)
        model.fit(x_train, y_train)
        joblib.dump(model, model_path)
        print("✅ Decision Tree model trained and saved successfully.")

    # Predict & Evaluate
    y_pred = model.predict(x_test)
    calculateMetrics("Decision Tree", y_pred, y_test)

    return render(request, 'prediction.html', {
        'algorithm': 'Decision Tree',
        'accuracy': f"{accuracy[-1]:.2f}%",
        'precision': f"{precision[-1]:.2f}%",
        'recall': f"{recall[-1]:.2f}%",
        'fscore': f"{fscore[-1]:.2f}%"
    })

from sklearn.tree import DecisionTreeClassifier
import os
import joblib
from django.shortcuts import render

def train_dt_view(request):
    global x_train, x_test, y_train, y_test
    global accuracy, precision, recall, fscore

    if x_train is None or y_train is None:
        return render(request, 'prediction.html', {'error': '❌ Please upload and split the dataset first.'})

    os.makedirs("model", exist_ok=True)   # ✅ Fixed typo
    model_path = "model/decision_tree.pkl"

    # Load or Train Decision Tree
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print("✅ Decision Tree model loaded successfully.")
    else:
        print("❌ Decision Tree model not found. Training new one...")
        model = DecisionTreeClassifier(random_state=42)
        model.fit(x_train, y_train)
        joblib.dump(model, model_path)
        print("✅ Decision Tree model trained and saved successfully.")

    # Predict & Evaluate
    y_pred = model.predict(x_test)
    calculateMetrics("Decision Tree", y_pred, y_test)

    return render(request, 'prediction.html', {
        'algorithm': 'Decision Tree',
        'accuracy': f"{accuracy[-1]:.2f}%",
        'precision': f"{precision[-1]:.2f}%",
        'recall': f"{recall[-1]:.2f}%",
        'fscore': f"{fscore[-1]:.2f}%"
   })


# Global metrics (must be filled when each model is trained/evaluated)
accuracy = []
precision = []
recall = []
fscore = []

def performance_summary_view(request):
    global accuracy, precision, recall, fscore

    algorithm_names = ["rf_classifier", "xgb_classifier", "decision_tree",]

    # Ensure all models have been evaluated
    if len(accuracy) < len(algorithm_names):
        return render(request, 'prediction.html', {
            'error': '❌ Not all models have been evaluated yet.'
        })

    # Create table
    columns = ["Algorithm Name", "Precision", "Recall", "F1 Score", "Accuracy"]
    values = []
    for i in range(len(algorithm_names)):
        values.append([
            algorithm_names[i],
            round(precision[i], 2),
            round(recall[i], 2),
            round(fscore[i], 2),
            round(accuracy[i], 2)
        ])

    temp = pd.DataFrame(values, columns=columns)

    # Save plots in static/images
    static_images_dir = os.path.join('static', 'images')
    os.makedirs(static_images_dir, exist_ok=True)

    chart_path = os.path.join(static_images_dir, 'performance_chart.png')
    pie_path = os.path.join(static_images_dir, 'accuracy_pie.png')

    # --- 📊 Bar charts (Precision, Recall, F1, Accuracy) ---
    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    fig.suptitle("Performance Metrics of Different Models", fontsize=16, color="black")

    axs[0, 0].bar(temp["Algorithm Name"], temp["Precision"], color='skyblue')
    axs[0, 0].set_title("Precision", color="black")
    axs[0, 0].tick_params(axis='x', rotation=15)

    axs[0, 1].bar(temp["Algorithm Name"], temp["Recall"], color='orange')
    axs[0, 1].set_title("Recall", color="black")
    axs[0, 1].tick_params(axis='x', rotation=15)

    axs[1, 0].bar(temp["Algorithm Name"], temp["F1 Score"], color='green')
    axs[1, 0].set_title("F1 Score", color="black")
    axs[1, 0].tick_params(axis='x', rotation=15)

    axs[1, 1].bar(temp["Algorithm Name"], temp["Accuracy"], color='purple')
    axs[1, 1].set_title("Accuracy", color="black")
    axs[1, 1].tick_params(axis='x', rotation=15)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(chart_path)
    plt.close()

    # --- 📊 Pie chart for Accuracy comparison ---
    plt.figure(figsize=(6,6))
    plt.pie(
        temp["Accuracy"], 
        labels=temp["Algorithm Name"], 
        autopct='%1.1f%%', 
        startangle=140
    )
    plt.title("Accuracy Distribution Across Models", fontsize=14, color="black")
    plt.savefig(pie_path)
    plt.close()

    return render(request, 'prediction.html', {
        'table': temp.to_html(classes='table table-bordered table-hover', index=False),
        'chart_url': '/static/images/performance_chart.png',
        'pie_url': '/static/images/accuracy_pie.png'
    })

from django.shortcuts import render
from django.core.files.storage import default_storage
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import LabelEncoder

def predict_view(request):
    if request.method == 'POST' and request.FILES.get('file'):
        # Step 1: Save and read uploaded test file
        uploaded_file = request.FILES['file']
        file_path = default_storage.save(uploaded_file.name, uploaded_file)
        test = pd.read_csv(default_storage.path(file_path), low_memory=False)
        default_storage.delete(file_path)

        # Step 2: Clean column names
        test.columns = test.columns.str.strip()

        # Step 3: Drop target column if present
        target_col = "compromised"
        if target_col in test.columns:
            test = test.drop(columns=[target_col])

        # Step 4: Handle missing values
        if test.isnull().sum().sum() > 0:
            test = test.dropna()

        # Step 5: Handle duplicates
        if test.duplicated().sum() > 0:
            test = test.drop_duplicates()

        # Step 6: Encode categorical columns
        for col in test.select_dtypes(include=["object"]).columns:
            test[col] = LabelEncoder().fit_transform(test[col])

        # Step 7: Load trained model
        model_path = "model/xgb_classifier.pkl"
        if not os.path.exists(model_path):
            return render(request, "prediction.html", {
                "error": "❌ Trained XGBoost model not found. Please train the model first."
            })
        xgb_model = joblib.load(model_path)

        # Step 8: Ensure test features align with training features
        test_features = test.reindex(columns=xgb_model.feature_names_in_, fill_value=0)

        # Step 9: Predict
        pred = xgb_model.predict(test_features)

        # Step 10: Map numeric predictions to labels
        labels = {0: "Human", 1: "Robot"}
        pred_mapped = [labels.get(p, "Unknown") for p in pred]

        # Step 11: Add predictions to dataframe
        test['prediction'] = pred
        test['predicted_labels'] = pred_mapped

        # Step 12: Render predictions (first 100 rows)
        return render(request, "prediction.html", {
            "predict": test.head(100).to_html(classes="table table-bordered", index=False)
        })

    # If GET request, render upload form
    return render(request, "prediction.html", {"test": True})



