import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Student Marks Prediction", layout="wide")
st.title("Student Marks Prediction (Linear Regression)")


@st.cache_data
def load_data(n_samples: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    study_hours = np.round(rng.uniform(0.5, 10.0, n_samples), 1)
    exam_marks = np.round(
        np.clip(32.0 + 6.2 * study_hours + rng.normal(0, 5.5, n_samples), 0.0, 100.0),
        1,
    )
    return pd.DataFrame({"study_hours": study_hours, "exam_marks": exam_marks})


@st.cache_resource
def train_model(df: pd.DataFrame):
    X = df[["study_hours"]]
    y = df["exam_marks"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": r2_score(y_test, y_pred),
    }
    return model, X_train, y_train, X_test, y_test, metrics


df = load_data()
model, X_train, y_train, X_test, y_test, metrics = train_model(df)

slope = float(model.coef_[0])
intercept = float(model.intercept_)
st.write(f"**Learned Equation:** `marks = {intercept:.2f} + {slope:.2f} * study_hours`")

c1, c2, c3 = st.columns(3)
c1.metric("MAE", f"{metrics['mae']:.2f}")
c2.metric("RMSE", f"{metrics['rmse']:.2f}")
c3.metric("R²", f"{metrics['r2']:.4f}")

hours = st.slider("Study Hours", min_value=0.0, max_value=12.0, value=6.0, step=0.5)
pred_marks = float(model.predict(pd.DataFrame({"study_hours": [hours]}))[0])
st.success(f"Predicted Marks for {hours:.1f} study hours: **{pred_marks:.2f}**")

# DataFrame with matching column name eliminates the sklearn feature-name warning
line_df = pd.DataFrame({
    "study_hours": np.linspace(df["study_hours"].min(), df["study_hours"].max(), 200)
})
line_y = model.predict(line_df)

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(X_train["study_hours"], y_train, alpha=0.65, label="Train Data")
ax.scatter(X_test["study_hours"], y_test, alpha=0.85, marker="s", label="Test Data")
ax.plot(line_df["study_hours"], line_y, linewidth=2.5, label="Linear Regression Fit")
ax.scatter([hours], [pred_marks], s=110, zorder=5, label=f"{hours:.1f}h Prediction ({pred_marks:.1f})")

ax.set_title("Linear Regression: Study Hours vs. Exam Marks")
ax.set_xlabel("Study Hours")
ax.set_ylabel("Examination Marks")
ax.legend()
ax.grid(True, linestyle="--", alpha=0.4)
fig.tight_layout()

st.pyplot(fig)
plt.close(fig)
