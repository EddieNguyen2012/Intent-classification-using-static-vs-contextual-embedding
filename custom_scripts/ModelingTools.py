import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    precision_score,
    confusion_matrix
)

def evaluate_model(model, X, y, figsize=(15, 12)):
    y_pred = model.predict(X)

    print(f"Accuracy:  {accuracy_score(y, y_pred):.4f}")
    print(f"F1-Macro:  {f1_score(y, y_pred, average='macro'):.4f}")
    print(f"Recall:    {recall_score(y, y_pred, average='macro'):.4f}")
    print(f"Precision: {precision_score(y, y_pred, average='macro'):.4f}")

    cm = confusion_matrix(y, y_pred)

    plt.figure(figsize=figsize)
    sns.heatmap(cm, cmap="Blues", annot=False)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.show()

