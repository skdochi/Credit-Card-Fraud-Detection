# Data Displaying
import pandas as pd
df = pd.read_csv("creditcard.csv") # df : Data Frame
df.head()

df["Class"].value_counts()

# Data Checking (either missing or duplicate)
#               (Model might get confused, so we clean the data)
df.isnull().sum().sum()
# Checks each cell as empty or not
# Two sum() add, first per column then in total

df.duplicated().sum() # Checking duplicates

df = df.drop_duplicates()

df.shape

# Splitting The Dataset, Putting Answers in (y), and The Info in (x)
# The AI mustn't have the answers, otherwise it will memorize
x = df.drop(columns="Class")
y = df["Class"]
print(x.shape) # Displaying
print("(",y.shape[0],")")

from sklearn.model_selection import train_test_split
# x train y train : study rows with answers (80%)
# x test y test   : exam rows, AI wont see till the end (20%)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2 # Putting 20% of the rows in the exam
    ,stratify=y, random_state=42 # Repeatable shuffle for same split every time
)

print(x_train.shape)
print("(",y_train.shape[0],")")

print(y_train.value_counts())
print(y_test.value_counts())

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=1000)
)

# Training 1st model
model.fit(x_train, y_train)
predictions = model.predict(x_test) # Guessing on the exam with no answers
# Grading the 1st model
from sklearn.metrics import classification_report
print(classification_report(y_test, predictions))

from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)

rf.fit(x_train, y_train) # 2nd Model Training
rf_predictions = rf.predict(x_test)
print(classification_report(y_test, rf_predictions)) # Grading the 2nd Model

rf_train_predictions = rf.predict(x_train)
print(classification_report(y_train, rf_train_predictions))

lr_train_predictions = model.predict(x_train)
print(classification_report(y_train, lr_train_predictions))

rf2 = RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1)
rf2.fit(x_train, y_train)

print("TRAIN:")
print(classification_report(y_train, rf2.predict(x_train)))
print("TEST:")
print(classification_report(y_test, rf2.predict(x_test)))

for d in [4, 6, 8, 12]:
    m = RandomForestClassifier(n_estimators=100, max_depth=d, class_weight="balanced", random_state=42, n_jobs=-1)
    m.fit(x_train, y_train)
    tr = classification_report(y_train, m.predict(x_train), output_dict=True)["1"]["recall"]
    te = classification_report(y_test, m.predict(x_test), output_dict=True)["1"]["recall"]
    print("depth", d, "| train recall", round(tr, 2), "| test recall", round(te, 2))
