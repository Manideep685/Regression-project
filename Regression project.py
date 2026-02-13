import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# =========================
# Load dataset
# =========================
df = pd.read_csv("StudentPerformanceFactors.csv")

# =========================
# Encode all categorical columns
# =========================
for col in df.select_dtypes(include='object').columns:
    df[col] = LabelEncoder().fit_transform(df[col])

# =========================
# Features & Target
# =========================
features = [
    'Hours_Studied',
    'Attendance',
    'Parental_Involvement',
    'Access_to_Resources',
    'Extracurricular_Activities',
    'Sleep_Hours',
    'Previous_Scores',
    'Motivation_Level',
    'Gender',
    'Internet_Access'
]

X = df[features]
y = df['Exam_Score']   # 🎯 TARGET

# =========================
# Scaling
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# Train-test split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# =========================
# Train model
# =========================
model = LinearRegression()
model.fit(X_train, y_train)

# =========================
# Evaluation
# =========================
y_pred = model.predict(X_test)

print("\nModel Evaluation:")
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# =========================
# Plot Actual vs Predicted
# =========================
plt.figure(figsize=(6, 5))
plt.scatter(y_test, y_pred, color='blue')
plt.xlabel("Actual Exam Score")
plt.ylabel("Predicted Exam Score")
plt.title("Actual vs Predicted Exam Score")
plt.show()

# =========================
# User Prediction
# =========================
print("\n------ Predict Exam Score ------")

try:
    Hours_Studied = float(input("Hours Studied: "))
    Attendance = float(input("Attendance: "))
    Parental_Involvement = float(input("Parental Involvement (0=Low,1=Medium,2=High): "))
    Access_to_Resources = float(input("Access to Resources (0=Low,1=Medium,2=High): "))
    Extracurricular_Activities = int(input("Extracurricular Activities (0=No,1=Yes): "))
    Sleep_Hours = float(input("Sleep Hours: "))
    Previous_Scores = float(input("Previous Scores: "))
    Motivation_Level = float(input("Motivation Level (0=Low,1=Medium,2=High): "))
    Gender = int(input("Gender (0=Female,1=Male): "))
    Internet_Access = int(input("Internet Access (0=No,1=Yes): "))

    user_df = pd.DataFrame([[
        Hours_Studied, Attendance, Parental_Involvement,
        Access_to_Resources, Extracurricular_Activities,
        Sleep_Hours, Previous_Scores, Motivation_Level,
        Gender, Internet_Access
    ]], columns=features)

    user_scaled = scaler.transform(user_df)
    predicted_score = model.predict(user_scaled)[0]

    print(f"\nPredicted Exam Score: {predicted_score:.2f}")

except Exception as e:
    print("Error occurred:", e)
