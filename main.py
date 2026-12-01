# ==========================================
# AGRICULTURAL CROP SELECTION AGENT
# ==========================================

# 1. Import Libraries

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# ==========================================
# 2. LOAD DATASET
# ==========================================

data = pd.read_csv("dataset/Crop_recommendation.csv")

print("Dataset Loaded Successfully!")

print("\nFirst Five Rows:")
print(data.head())

print("\nDataset Shape:")
print(data.shape)

print("\nDataset Information:")
data.info()

print("\nMissing Values:")
print(data.isnull().sum())

print("\nStatistical Summary:")
print(data.describe())

print("\nAvailable Crops:")
print(data['label'].unique())


# ==========================================
# 3. DATA VISUALIZATION
# ==========================================

# Crop Distribution

plt.figure(figsize=(12, 6))

sns.countplot(data=data, x='label')

plt.title("Distribution of Different Crops")
plt.xlabel("Crops")
plt.ylabel("Number of Records")
plt.xticks(rotation=90)

plt.tight_layout()
plt.show()


# Correlation Heatmap

plt.figure(figsize=(10, 7))

sns.heatmap(
    data.drop(columns=['label']).corr(),
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title("Correlation Between Agricultural Parameters")
plt.tight_layout()
plt.show()


# Soil Nutrient Distribution

plt.figure(figsize=(10, 6))

sns.boxplot(data=data[['N', 'P', 'K']])

plt.title("Distribution of Soil Nutrients")
plt.xlabel("Nutrients")
plt.ylabel("Values")

plt.tight_layout()
plt.show()


# ==========================================
# 4. FEATURE SELECTION
# ==========================================

# Input Features
X = data.drop('label', axis=1)

# Target Variable
y = data['label']


# ==========================================
# 5. TRAIN-TEST SPLITTING
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==========================================
# 6. RANDOM FOREST MODEL
# ==========================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train Model

model.fit(X_train, y_train)

print("\nModel Training Completed!")


# ==========================================
# 7. MODEL EVALUATION
# ==========================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# ==========================================
# 8. SAVE TRAINED MODEL
# ==========================================

joblib.dump(model, "crop_model.pkl")

print("\nModel Saved Successfully!")


# ==========================================
# 9. AGRICULTURAL CROP SELECTION AGENT
# ==========================================

class AgriculturalCropAgent:

    def __init__(self, model):
        self.model = model

    def recommend_crop(self, input_data):

        # Convert input into DataFrame

        input_df = pd.DataFrame(
            [input_data],
            columns=X.columns
        )

        # Predict Suitable Crop

        prediction = self.model.predict(input_df)[0]

        # Get Prediction Probabilities

        probabilities = self.model.predict_proba(input_df)[0]

        # Rank Crops According to Probability

        crop_scores = sorted(
            zip(self.model.classes_, probabilities),
            key=lambda x: x[1],
            reverse=True
        )

        # Display Results

        print("\n====================================")
        print(" AGRICULTURAL CROP RECOMMENDATION")
        print("====================================")

        print("\nBest Recommended Crop:", prediction)

        print("\nTop 3 Crop Recommendations:")

        for crop, score in crop_scores[:3]:

            print(f"{crop}: {score * 100:.2f}%")

        print("\n====================================")


# ==========================================
# 10. FARMER INPUT SYSTEM
# ==========================================

def get_farmer_input():

    print("\n====================================")
    print("       FARMER INPUT SYSTEM")
    print("====================================")

    try:

        # Taking input from farmer

        N = float(input("Enter Nitrogen value: "))

        P = float(input("Enter Phosphorus value: "))

        K = float(input("Enter Potassium value: "))

        temperature = float(input("Enter Temperature (Celsius): "))

        humidity = float(input("Enter Humidity (%): "))

        ph = float(input("Enter Soil pH: "))

        rainfall = float(input("Enter Rainfall (mm): "))


        # Input validation

        if min(N, P, K, rainfall) < 0:
            print("Error: Nutrients and rainfall cannot be negative.")
            return None

        if not 0 <= ph <= 14:
            print("Error: Soil pH must be between 0 and 14.")
            return None

        if not 0 <= humidity <= 100:
            print("Error: Humidity must be between 0 and 100.")
            return None


        # Store input in dictionary

        farmer_data = {
            'N': N,
            'P': P,
            'K': K,
            'temperature': temperature,
            'humidity': humidity,
            'ph': ph,
            'rainfall': rainfall
        }

        return farmer_data

    except ValueError:

        print("Error: Please enter valid numerical values.")

        return None


# ==========================================
# 11. CREATE AGENT
# ==========================================

agent = AgriculturalCropAgent(model)


# ==========================================
# 12. GET FARMER INPUT AND RECOMMEND CROP
# ==========================================

farmer_input = get_farmer_input()

if farmer_input is not None:

    agent.recommend_crop(farmer_input)

else:

    print("\nRecommendation could not be generated.")


# ==========================================
# PROJECT EXECUTION COMPLETED
# ==========================================

print("\nAgricultural Crop Selection Agent Executed Successfully!")