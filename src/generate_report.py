"""Builds project_report.pdf from the files in results/. Run the notebook first."""
from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
NAVY, TEAL, GRAY, LIGHT = map(colors.HexColor, ("#14283F", "#007F86", "#526477", "#EEF4F7"))
COLAB = "https://colab.research.google.com/drive/1wNnHVAwGeUU82kQzFeq228kqkN4zZXkc?usp=sharing"
TEAM = ["Eng: Ahmed Mahrous Ragab", "Eng: Ahmed Alwaer Ali", "Eng: Abanoub Nady Shenouda"]
WIDTH = A4[0] - 80

def style(name, size, color=NAVY, center=False, bold=False, **kw):
    return ParagraphStyle(name, fontName="Helvetica-Bold" if bold else "Helvetica", fontSize=size,
                          leading=size * 1.45, textColor=color, alignment=1 if center else 0, **kw)

H0 = style("h0", 32, center=True, bold=True, spaceAfter=10)
H1 = style("h1", 17, bold=True, spaceBefore=12, spaceAfter=10, keepWithNext=1)
H2 = style("h2", 12.5, TEAL, bold=True, spaceBefore=8, spaceAfter=6, keepWithNext=1)
BODY = style("body", 10.5, spaceAfter=7)
CENTER = style("center", 12, GRAY, center=True)
CSUB = style("csub", 16, TEAL, center=True, bold=True, spaceAfter=8)

story = []
h1 = lambda t: story.append(Paragraph(t, H1))
h2 = lambda t: story.append(Paragraph(t, H2))
p = lambda t: story.append(Paragraph(t, BODY))
bullets = lambda items: [p("• " + i) for i in items]

def table(rows):
    cells = [[Paragraph(str(v), BODY) for v in r] for r in rows]
    t = Table(cells, colWidths=[WIDTH / len(rows[0])] * len(rows[0]), repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), LIGHT), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#CDD8E0"))]))
    story.extend([KeepTogether(t), Spacer(1, 10)])

def figure(name, caption, max_h=250):
    w, h = ImageReader(str(RES / name)).getSize()
    k = min(WIDTH / w, max_h / h)
    story.append(KeepTogether([Image(str(RES / name), w * k, h * k),
                               Paragraph(caption, style("cap", 9, GRAY, center=True, spaceAfter=10))]))

reg = pd.read_csv(RES / "regression_comparison.csv")
clf = pd.read_csv(RES / "classification_comparison.csv").set_index("Model")
clu = pd.read_csv(RES / "cluster_profile.csv")
sil = pd.read_csv(RES / "silhouette_by_k.csv").set_index("K")["Silhouette"]
inertia = pd.read_csv(RES / "elbow_results.csv").set_index("K")["Inertia"]
lin, poly = reg.iloc[0], reg.iloc[1]

# Cover
story += [Spacer(1, 50), Paragraph("BADR UNIVERSITY IN ASSIUT", CSUB),
          Paragraph("Faculty of Artificial Intelligence and Data Management", CENTER), Spacer(1, 70),
          Paragraph("FactoryGuard AI", H0), Paragraph("Intelligent Predictive Maintenance System", CSUB),
          Paragraph("Machine Learning Capstone Project", CENTER), Spacer(1, 60),
          Paragraph("<b>Prepared By</b>", CENTER)]
story += [Paragraph(n, CENTER) for n in TEAM]
story += [Spacer(1, 30), Paragraph("<b>Teaching Assistant</b><br/>Eng: Nosaiba", CENTER), Spacer(1, 30),
          Paragraph("Academic Year 2026-2027<br/>Fall Semester", CENTER), PageBreak()]

def page(title):
    if not isinstance(story[-1], PageBreak):
        story.append(PageBreak())
    h1(title)

def confusion_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name, cm in zip(axes, ["Logistic Regression", "Decision Tree"],
                            [[[1594, 338], [12, 56]], [[1918, 14], [20, 48]]]):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Normal", "Failure"], yticklabels=["Normal", "Failure"])
        ax.set(title=name, xlabel="Predicted", ylabel="Actual")
    fig.tight_layout()
    fig.savefig(RES / "confusion_matrices.png", dpi=200)
    plt.close(fig)
    figure("confusion_matrices.png", "Confusion matrices on the 2,000 test records")

def metrics(name):
    table([["Metric", "Result"]] + [[m, f"{clf.loc[name, m]:.2%}"] for m in clf.columns])

page("Table of Contents")
for t in ["Executive Summary", "Introduction and Problem Statement", "Project Objectives", "Dataset Description",
          "Data Cleaning and Preprocessing", "Exploratory Data Analysis", "Linear Regression",
          "Machine Failure Classification", "Classification Models Comparison", "K-Means Clustering",
          "Cluster Profiling and Risk Analysis", "Combined Models Visualization", "Limitations and Future Work",
          "Conclusion", "References and Project Links"]:
    n = sum(1 for f in story if getattr(f, "_toc", False)) + 1
    item = Paragraph(f"{n}. {t}", style(f"toc{n}", 12, spaceAfter=8))
    item._toc = True
    story.append(item)

page("1. Executive Summary")
p("FactoryGuard AI is a machine learning project that supports industrial condition monitoring and data-driven maintenance planning. It uses 10,000 records from the AI4I 2020 Predictive Maintenance Dataset and applies regression, classification and clustering.")
table([["Task", "Model", "Key result"],
       ["Regression", "Linear Regression", f"R2 = {lin.R2:.4f}"],
       ["Regression (extension)", "Polynomial, degree 3", f"R2 = {poly.R2:.4f}"],
       ["Classification", "Logistic Regression", f"Recall = {clf.loc['Logistic Regression','Recall']:.2%}"],
       ["Classification", "Decision Tree", f"F1 = {clf.loc['Decision Tree','F1-Score']:.2%}"],
       ["Clustering", "K-Means (K = 3)", f"Silhouette = {sil[3]:.4f}"]])
h1("2. Introduction and Problem Statement")
p("Unexpected equipment failures can cause production interruptions, maintenance expenses and reduced operational efficiency.")
p("Machine learning can help identify abnormal operating conditions, estimate important physical quantities and discover operating patterns associated with failures.")
h1("3. Project Objectives")
bullets(["Estimate machine torque using Linear Regression.", "Detect machine failures using Logistic Regression.",
         "Evaluate Decision Tree classification as an alternative.", "Discover operating patterns using K-Means.",
         "Analyze failure rates across operating clusters.", "Save trained models for reproducible future use."])

page("4. Dataset Description")
p("The AI4I 2020 Predictive Maintenance Dataset is a synthetic industrial dataset designed to reflect realistic manufacturing conditions.")
table([["Property", "Value"], ["Source", "UCI Machine Learning Repository"], ["Total records", "10,000"],
       ["Original columns", "14"], ["Missing values", "0"], ["Normal records", "9,661"],
       ["Failure records", "339"], ["Failure percentage", "3.39%"]])
h2("Dataset Features")
table([["Feature", "Description"], ["UDI / Product ID", "Record and product identifiers"], ["Type", "Product quality category (L, M, H)"],
       ["Air temperature", "Ambient temperature in Kelvin"], ["Process temperature", "Process temperature in Kelvin"],
       ["Rotational speed", "Machine speed in rpm"], ["Torque", "Rotational torque in Nm"], ["Tool wear", "Tool wear in minutes"],
       ["Machine failure", "0 = normal, 1 = failure"], ["TWF", "Tool wear failure"], ["HDF", "Heat dissipation failure"],
       ["PWF", "Power failure"], ["OSF", "Overstrain failure"], ["RNF", "Random failure"]])

page("5. Data Cleaning and Preprocessing")
table([["Step", "Method"], ["Missing values / duplicates", "Checked: none found"], ["Identifiers", "UDI and Product ID removed"],
       ["Encoding", "One-Hot Encoding of Type"], ["Outliers", "Kept, because extreme conditions can indicate failures"],
       ["Data splitting", "80% training, 20% testing, random_state = 42"], ["Class imbalance", "Stratified split and class weighting"],
       ["Scaling", "StandardScaler, fitted on training data for supervised models"],
       ["Leakage prevention", "Failure-type flags excluded from inputs"]])

page("6. Exploratory Data Analysis")
p("The dataset is highly imbalanced: machine failures are only 3.39% of all records, so accuracy alone is not enough to judge a classifier.")
figure("class_distribution.png", "Product type and failure distribution")
figure("feature_distributions.png", "Distributions of the numerical features", 260)
figure("correlation_matrix.png", "Correlation matrix", 290)
bullets(["Torque and rotational speed are strongly and inversely correlated (r = -0.88).",
         "Air and process temperature are strongly positively correlated (r = 0.88).",
         "Torque (r = 0.19) and tool wear (r = 0.11) have the largest linear correlations with failure."])
figure("boxplots.png", "Boxplots used for outlier inspection", 260)
figure("failure_types.png", "Failure types", 220)
p("Failure-type flags overlap. 9 failures have no flag, and 18 records flagged RNF are not labelled as machine failures.")

page("7. Linear Regression")
p("Linear Regression estimates machine torque from the operating parameters and product category.")
table([["Metric", "Result"], ["Mean Squared Error", f"{lin.MSE:.4f}"], ["Root Mean Squared Error", f"{lin.RMSE:.4f} Nm"], ["R2 Score", f"{lin.R2:.4f}"]])
p(f"The model explains {lin.R2:.2%} of the torque variance on the test set. The curve in the plot shows a non-linear relationship that a straight-line model cannot capture, and {int(lin.iloc[4])} predictions are negative, which is physically impossible.")
figure("regression_plot.png", "Actual vs predicted torque, and residuals", 220)
h2("Extension: Polynomial Regression (degree 3)")
table([["Model", "MSE", "RMSE (Nm)", "R2", "Negative predictions"]] +
      [[r.Model, f"{r.MSE:.4f}", f"{r.RMSE:.4f}", f"{r.R2:.4f}", int(r.iloc[4])] for _, r in reg.iterrows()])
p("Polynomial features let the model follow the curve, which improves R2 and removes the negative predictions.")

page("8. Machine Failure Classification")
h2("8.1 Logistic Regression")
p("Trained with balanced class weights to improve failure detection.")
metrics("Logistic Regression")
p("It detected 56 of the 68 actual failures but raised 338 false alarms.")
h2("8.2 Decision Tree")
p("Tuned with GridSearchCV and 5-fold stratified cross-validation using F1-score. Best parameters: max_depth = 10, min_samples_split = 10, min_samples_leaf = 1, no class weighting.")
metrics("Decision Tree")
p("It detected 48 actual failures and reduced false alarms to 14.")

page("9. Classification Models Comparison")
table([["Metric", "Logistic Regression", "Decision Tree"]] +
      [[m] + [f"{clf.loc[n, m]:.2%}" for n in ("Logistic Regression", "Decision Tree")] for m in clf.columns] +
      [["True Negatives", 1594, 1918], ["False Positives", 338, 14], ["False Negatives", 12, 20], ["True Positives", 56, 48]])
confusion_figure()
figure("classification_comparison.png", "Metric comparison", 165)
p("<b>Precision-recall trade-off:</b> the Decision Tree has the better F1-score and far fewer false alarms. Logistic Regression has higher recall and misses fewer failures. The final choice depends on the cost of a missed failure compared with an unnecessary inspection.")

page("10. K-Means Clustering")
p("K-Means was applied to the five standardized numerical measurements without using failure labels.")
p(f"Inertia falls from {inertia[1]:,.0f} (K=1) to {inertia[2]:,.0f} (K=2) and {inertia[3]:,.0f} (K=3), then decreases more slowly. K = 3 also has the highest silhouette score among K = 2 to 10.")
figure("elbow_method.png", "Elbow method", 230)
table([["Metric", "Result"], ["Number of clusters", "3"], ["Inertia", f"{inertia[3]:.4f}"], ["Silhouette score", f"{sil[3]:.4f}"]])
figure("cluster_scatter.png", "Clusters by speed/torque and by air/process temperature", 220)
p("The low silhouette score shows noticeable overlap. The clusters are useful for exploration but are not strongly separated groups.")

page("11. Cluster Profiling and Risk Analysis")
table([["Cluster", "Records", "Failures", "Failure rate"]] +
      [[int(r.Cluster), int(r["Total Samples"]), int(r["Total Failures"]), f"{r['Failure Rate (%)']:.2f}%"] for _, r in clu.iterrows()])
table([["Cluster", "Air temp. (K)", "Process temp. (K)", "Speed (rpm)", "Torque (Nm)", "Tool wear (min)"]] +
      [[int(r.Cluster)] + [f"{r[c]:.1f}" for c in ("Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]")] for _, r in clu.iterrows()])
bullets(["Cluster 0: higher temperatures and the highest observed failure rate.", "Cluster 1: lower temperatures.",
         "Cluster 2: higher rotational speed and lower torque."])
figure("cluster_risk.png", "Observed failure rate by cluster", 250)
p("These are associations between operating patterns and failures. They do not prove causation.")

page("12. Combined Models Visualization")
figure("combined_models.png", "Regression, classification and clustering side by side", 220)
table([["Learning task", "Selected model", "Key metric"], ["Regression", "Linear Regression (baseline)", f"R2: {lin.R2:.4f}"],
       ["Classification", "Decision Tree", f"F1: {clf.loc['Decision Tree','F1-Score']:.4f}"], ["Clustering", "K-Means", f"Silhouette: {sil[3]:.4f}"]])
p("These metrics measure different properties and should not be compared with each other.")

h1("13. Limitations and Future Work")
h2("Limitations")
bullets(["The dataset is synthetic, not real factory measurements.", "Failure classes are highly imbalanced.",
         "Linear Regression produces some unrealistic torque estimates.", "Clusters overlap considerably.",
         "The classifiers do not predict when a future failure will happen.", "Industrial deployment needs independent validation."])
h2("Future Work")
bullets(["Random Forest Regression, and Random Forest / XGBoost Classification.", "Classification threshold optimization.",
         "PCA and alternative clustering methods.", "Validation on real sensor data.", "Interactive maintenance dashboard."])

page("14. Conclusion")
p("FactoryGuard AI demonstrates an end-to-end machine learning workflow: data acquisition, preprocessing, exploratory analysis, training, evaluation, visualization and model saving.")
p(f"Linear Regression explained {lin.R2:.2%} of torque variance ({poly.R2:.2%} with polynomial features), the Decision Tree reached an F1-score of {clf.loc['Decision Tree','F1-Score']:.2%}, and K-Means identified three operating groups.")
h2("Challenges")
bullets(["Severe class imbalance made accuracy unreliable.", "The non-linear speed-torque relationship limited the linear model.",
         "Overlapping operating conditions gave weakly separated clusters.", "Failure-type flags had to be excluded to avoid leakage."])
p("The project shows the potential of machine learning for condition monitoring and maintenance planning, while recognizing the limits of synthetic data.")

page("15. References and Project Links")
link = lambda url, text: p(f'<link href="{url}" color="#007F86"><u>{text}</u></link>')
h2("Dataset Source")
link("https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset", "UCI - AI4I 2020 Predictive Maintenance Dataset")
p("Dataset DOI: 10.24432/C5HS5C")
h2("Machine Learning Documentation")
link("https://scikit-learn.org/stable/", "Scikit-learn Documentation")
h2("Google Colab Notebook")
link(COLAB, "Open FactoryGuard AI Google Colab Notebook")
link(COLAB, COLAB)
story.append(Spacer(1, 25))
p("<b>Prepared by:</b><br/>" + "<br/>".join(TEAM))
p("<b>Teaching Assistant:</b> Eng: Nosaiba")

def footer(c, d):
    c.saveState()
    c.setStrokeColor(TEAL); c.line(40, 35, A4[0] - 40, 35)
    c.setFont("Helvetica", 9); c.setFillColor(GRAY)
    c.drawString(40, 22, "FactoryGuard AI | Machine Learning Capstone Project")
    c.drawRightString(A4[0] - 40, 22, f"Page {d.page}")
    c.restoreState()

SimpleDocTemplate(str(ROOT / "project_report.pdf"), pagesize=A4, leftMargin=40, rightMargin=40,
                  topMargin=45, bottomMargin=45, title="FactoryGuard AI",
                  author=", ".join(TEAM)).build(story, onLaterPages=footer)
