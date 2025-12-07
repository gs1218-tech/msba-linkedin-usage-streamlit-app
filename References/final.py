import streamlit as st
import pandas as pd
import altair as alt
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import statsmodels.api as sm

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    accuracy_score,
    roc_auc_score,
    roc_curve,
    classification_report
)

# s=pd.read_csv(r"C:\Users\spang\Desktop\Programming 2 Final\social_media_usage.csv")
# print(s.shape)
# print(s.head())

# ##### Define a function called clean_sm that takes one input, x, and uses `np.where` to check whether x is equal to 1.
# ##### If it is, make the value of x = 1, otherwise make it 0.
# ##### Return x. Create a toy dataframe with three rows and two columns and test your function to make sure it works as expected

# def clean_sm(x):
#   return np.where(x == 1, 1, 0)

# toy = {
#     'Col1': [4,5,8],
#     'Col2':[1,0,6],
# }
# df = pd.DataFrame(toy)
# df

# print(clean_sm(df))

# ##### Create a new dataframe called "ss". Drop any missing values.
# ##### Perform exploratory analysis to examine how the features are related to the target.
# ss = {
#     'sm_li': s['web1h'].apply(clean_sm),
#     'income': s['income'],
#     'educ': s['educ2'],
#     'parent': s['par'],
#     'marital': s['marital'],
#     'female': s['gender'],
#     'age': s['age']
# }

# if 'income' in ss:
#   ss['income'] = np.where(ss['income'] > 9, np.nan, ss['income'])

# if 'educ' in ss:
#   ss['educ'] = np.where(ss['educ'] > 8, np.nan, ss['educ'])

# if 'parent' in ss:
#   ss['parent'] = np.where(ss['parent'] > 2, np.nan, ss['parent'])

# if 'marital' in ss:
#   ss['marital'] = np.where(ss['marital'] > 2, np.nan, ss['marital'])

# if 'female' in ss:
#   ss['female'] = np.where(ss['female'] > 2, np.nan, ss['female'])

# if 'age' in ss:
#   ss['age'] = np.where(ss['age'] > 98, np.nan, ss['age'])

# ss=pd.DataFrame(ss)
# ss=ss.dropna()
# print(ss)
# ss.describe()

# sns.pairplot(ss, diag_kind='kde')
# plt.show()

# ##### Create a target vector (y) and feature set (X)
# y = ss['sm_li']
# x = ss[['income','educ','parent','marital','female','age']]

# ##### Split the data into training and test sets.
# ##### Hold out 20% of the data for testing. Explain what each new object contains and how it is used in machine learning
# x_train, x_test, y_train, y_test = train_test_split(
#     x,
#     y,
#     test_size=0.2,
#     random_state=8675309,
#     stratify=y
# )

# """There are 4 objects created with this code based on 2 different sets of variables. X is stored with all of the predicter variables ('income','educ','parent','marital','female','age') being utilized in the model to predict the Y variable (user or not user/sm_li). Both X and Y values, there divided into two sets with 80% of the data being utilized for training (x_train and y_train) and 20% for testing the model (x_test and y_test). Once the model is run using the training data to try and predict Y based on X, then the test data is used to determine accuracy of the predictions."""

# ##### Instantiate a logistic regression model and set class_weight to balanced. Fit the model with the training data.

# logit_sk = LogisticRegression(class_weight="balanced", max_iter=1000)

# logit_sk.fit(x_train, y_train)

# y_pred = logit_sk.predict(x_test)
# y_prob = logit_sk.predict_proba(x_test)[:, 1]

# logit = LogisticRegression(class_weight="balanced")
# logit_model1 = sm.Logit(y_train, sm.add_constant(x_train)).fit()

# print(logit_model1.summary())

# ##### Evaluate the model using the testing data. What is the model accuracy for the model?
# ##### Use the model to make predictions and then generate a confusion matrix from the model.
# ##### Interpret the confusion matrix and explain what each number means.

# logit = LogisticRegression(class_weight="balanced")
# logit_test1 = sm.Logit(y_test, sm.add_constant(x_test)).fit()

# print(logit_test1.summary())

# cm = confusion_matrix(y_test, y_pred)

# cm_df = pd.DataFrame(cm,
#                      index=['Actual 0 (Not Linked In User)', 'Actual 1 (Linked In User)'],
#                      columns=['Pred 0 (Not Linked In User)', 'Pred 1 (Linked In User)'])
# cm_df = cm_df.loc[['Actual 1 (Linked In User)', 'Actual 0 (Not Linked In User)'], ['Pred 1 (Linked In User)', 'Pred 0 (Not Linked In User)']]
# print(cm_df.to_markdown())

# precision = precision_score(y_test, y_pred)
# print("\nPrecision:", precision)

# recall = recall_score(y_test, y_pred)
# print("Recall:", recall)

# accuracy = accuracy_score(y_test, y_pred)
# print("Accuracy:", accuracy)

# auc = roc_auc_score(y_test, y_prob)
# print("AUC:", auc)

# fpr, tpr, thresholds = roc_curve(y_test, y_prob)

# plt.plot(fpr, tpr, label=f"Model 1 ROC (AUC={auc:.3f})")
# plt.plot([0,1],[0,1], "k--")

# """The model accuracy is 71% (rounding up from 70.6) this means that per 100 samples it is correctly characterizing 71 of them as users or non-users.

# For the confusion matrix there are 4 quadrants that require explanation. Each quadrant is characterized by the intersection of if the sample is either actual or predicted and if the model predicted the value correctly or not. Beginning in the top left, this is the number of True Positives or the amount of samples (37) the model correctly predicted were LinkedIn users. Then shifting to top right these are the False Negatives, the amount of samples (15) the model thought were not users that actually were. Bottom left are the False Positives, which are the samples (27) that the the model were incorrectly predicted were users. Lastly, the bottom right are the True Negatives which are the samples (64) the model correctly predicted were not LinkedIn users.
# """

# ## Predictions based on the model.
# ## Printed 1 = Predicted User
# ## Printed 0 = Predicted Non-User
# person_a = pd.DataFrame({
#     "income":  [4],
#     "educ":    [3],
#     "parent":  [1],
#     "marital": [1],
#     "female":  [1],
#     "age":     [22]
# })

# pred_a = logit_sk.predict(person_a)[0]
# print("Prediction Persona A:", pred_a)

# person_b = pd.DataFrame({
#     "income":  [8],
#     "educ":    [7],
#     "parent":  [1],
#     "marital": [2],
#     "female":  [2],
#     "age":     [22]
# })

# pred_b = logit_sk.predict(person_b)[0]
# print("Prediction Persona B:", pred_b)

# person_c = pd.DataFrame({
#     "income":  [2],
#     "educ":    [7],
#     "parent":  [1],
#     "marital": [2],
#     "female":  [1],
#     "age":     [41]
# })

# pred_c = logit_sk.predict(person_c)[0]
# print("Prediction Persona C:", pred_c)

# ##### Use the results in the confusion matrix to calculate each of these metrics by hand.
# ##### Discuss each metric and give an actual example of when it might be the preferred metric of evaluation.
# ##### After calculating the metrics by hand, create a classification_report using sklearn and
# ##### check to ensure your metrics match those of the classification_report.

# TN, FP, FN, TP = cm.ravel()

# prec = TP/(TP+FP)
# print("Precision", prec)

# rec = TP/(TP+FN)
# print("Recall", rec)

# f1 = 2*((prec*rec)/(prec+rec))
# print("F1 Score", f1)

# class_report = classification_report(y_test, y_pred)
# print("Classification Report:")
# print(class_report)

# """Precision is the measurement indicating out of all the predicted positives how many of them were truly positive. This allows for minimization of False Postitives, which is important in situations where False Positives are costly. One example would be in identifying spam email. When looking for valid emails, it would be more beneficial to let a spam be marked as legitimate email (False Negative) versus missing an actually important email (False Positive).

# Recall indicates how well the model detects actual positives out of all of the positive predictions. This helps minimizing False Negatives, which is imperative when detecting a positive is needed. One great example of this would be in disease detection, where missing a positive could mean someone's life.

# F1 Score is a measurement that balances both Precision and Recall while punishing low values in either of them. F1 score is used when balancing the need for both a filter against negatives while ensuring postives are not heavily removed. An example of this would be for search engines where the need to return relevant results needs to be balanced with returning enough results that could be relevant to the search.
# """

# ##### Use the model to make predictions.
# ##### For instance, what is the probability that a high income (e.g. income=8), with a high level of education (e.g. 7),
# ##### non-parent who is married female and 42 years old uses LinkedIn?
# ##### How does the probability change if another person is 82 years old, but otherwise the same?

# person_42 = pd.DataFrame({
#     "income":  [8],
#     "educ":    [7],
#     "parent":  [2],  # non-parent
#     "marital": [1],  # married
#     "female":  [2],  # female (check your codebook)
#     "age":     [42]
# })

# prob_42 = logit_sk.predict_proba(person_42)[:, 1][0]
# print("Predicted probability (age 42):", prob_42)

# person_82 = pd.DataFrame({
#     "income":  [8],
#     "educ":    [7],
#     "parent":  [2],  # non-parent
#     "marital": [1],  # married
#     "female":  [2],  # female (check your codebook)
#     "age":     [82]
# })

# prob_82 = logit_sk.predict_proba(person_82)[:, 1][0]
# print("Predicted probability (age 82):", prob_82)

##################

# Cache wrapper

@st.cache_data
def load_and_train():
    # load original dataframe
    s = pd.read_csv("social_media_usage.csv")
    
    def clean_sm(x):
        return np.where(x == 1, 1, 0)

    ss = {
        "sm_li": s["web1h"].apply(clean_sm),
        "income": s["income"],
        "educ": s["educ2"],
        "parent": s["par"],
        "marital": s["marital"],
        "female": s["gender"],
        "age": s["age"],
    }

    ss = pd.DataFrame(ss)

    # missing value rules
    if 'income' in ss:
        ss['income'] = np.where(ss['income'] > 9, np.nan, ss['income'])

    if 'educ' in ss:
        ss['educ'] = np.where(ss['educ'] > 8, np.nan, ss['educ'])

    if 'age' in ss:
        ss['age'] = np.where(ss['age'] > 98, np.nan, ss['age'])

    if 'marital' in ss:
        ss['marital'] = np.where(ss['marital'] > 2, np.nan, ss['marital'])

    if 'parent' in ss:
        ss['parent'] = np.where(ss['parent'] > 2, np.nan, ss['parent'])

    if 'female' in ss:
        ss['female'] = np.where(ss['female'] > 2, np.nan, ss['female'])

    ss = ss.dropna()

    # features + target
    X_cols = ["income", "educ", "parent", "marital", "female", "age"]
    X = ss[X_cols]
    y = ss["sm_li"]

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=8675309, stratify=y
    )

    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    model.fit(x_train, y_train)

    # baseline for SHAP-style contributions
    baseline = x_train.mean()

    return model, X_cols, x_train, x_test, y_train, y_test, baseline


##################

#Steamlit functions prep


def predict_probability(model, user_row_df):
    """
    Takes a one-row DataFrame with columns matching X_cols.
    Returns the predicted probability of LinkedIn use.
    """
    return model.predict_proba(user_row_df)[0, 1]

######

###SHAP Prep
def shap_contributions(model, user_row_df, baseline_series, feature_names):
  
    coefs = model.coef_[0]                         # shape (6,)
    x = user_row_df[feature_names].values[0]       # shape (6,)
    x_base = baseline_series[feature_names].values # shape (6,)

    contributions = coefs * (x - x_base)

    shap_df = pd.DataFrame({
        "feature": feature_names,
        "contribution": contributions
    })
    return shap_df

######

###Libraries for labels

income_map = {
    1: "1:  Less than $10,000",
    2: "2:  $10,000 to under $20,000",
    3: "3:  $20,000 to under $30,000",
    4: "4:  $30,000 to under $40,000",
    5: "5:  $40,000 to under $50,000",
    6: "6:  $50,000 to under $75,000",
    7: "7:  $75,000 to under $100,000",
    8: "8:  $100,000 to under $150,000",
    9: "9:  $150,000 or more"
}

educ_map = {
    1: "1: Less than high school (Grades 1–8 or no formal schooling)",
    2: "2: High school incomplete (Grades 9–11 or Grade 12 with NO diploma)",
    3: "3: High school graduate (Grade 12 with diploma or GED)",
    4: "4: Some college, no degree (includes some community college)",
    5: "5: Two-year associate degree",
    6: "6: Four-year Bachelor’s degree (BA, BS, AB)",
    7: "7: Some postgraduate/professional schooling (no degree)",
    8: "8: Postgraduate/professional degree (MA, MS, PhD, MD, JD, etc.)"
}

marital_map = {
    1: "1: Married",
    2: "2: Not Married",
}


parent_map = {
    1: "1: Parent",
    2: "2: Non Parent",
}

gender_map = {
    1: "1: Male",
    2: "2: Female",
}

#####

###Building curve for app use

def build_curve_for_variable(model, base_row, var_name, feature_list):
    ranges = {
        "income": range(1, 10),
        "educ": range(1, 9),
        "parent": [1, 2],
        "marital": [1, 2],
        "female": [1, 2],
        "age": range(18, 91)
    }

    values = ranges[var_name]

    df_rows = []
    for v in values:
        row = base_row.copy()
        row[var_name] = v
        df_rows.append(row)

    df_curve = pd.DataFrame(df_rows, columns=feature_list)

    df_curve["probability"] = model.predict_proba(df_curve)[:, 1]
    return df_curve

#####
### Filling load_and_train
logit_sk, X_cols, x_train, x_test, y_train, y_test, baseline = load_and_train()


#########
#Streamlit App Layout
#########

st.set_page_config(
    page_title="LinkedIn Usage Explorer",
    layout="wide"
)

st.markdown(
    """
    <style>
    /* Center the main content and tighten width slightly */
    .block-container {
        max-width: 1100px;
        padding-top: 1rem;
        padding-bottom: 3rem;
    }

    /* Make metric widgets look a bit more card-like */
    [data-testid="stMetric"] {
        background-color: #5AC8FA;
        padding: 1rem;
        border-radius: 0.75rem;
        border: 1px solid #1f2933;
    }

    /* Give tabs a bit more breathing room */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
    }

    .stTabs [data-baseweb="tab"] {
        padding: 0.5rem 1.25rem;
        border-radius: 999px;
        background-color: #5AC8FA;
    }

    .stTabs [aria-selected="true"] {
        background-color: #1f2933;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True
)


st.title("LinkedIn Usage Probability Explorer")
st.write(
    "This app estimates the probability that someone uses LinkedIn based"
    "on their income, education, parental status, marital status, gender, and age."
)



tab1, tab2, tab3, tab4 = st.tabs(
    ["Prediction view", "Graph explorer", "Persona comparison", "Model performance"]
)




##########Prediction view
# TAB 1 – Prediction view with graph on top
with tab1:
    st.header("Individual prediction")

    
    chart_placeholder = st.empty()
    metric_placeholder = st.empty()

    st.markdown("---")  
    
    st.subheader("Adjust inputs")

    col_sliders1, col_sliders2 = st.columns(2)

    with col_sliders1:
        income = st.slider("Household income category", 1, 9, 6)
        st.caption(income_map[income])
        educ   = st.slider("Education (1 to 8)", 1, 8, 5)
        st.caption(educ_map[educ])
        parent = st.selectbox("Parent (1 = parent, 2 = non parent)", [1, 2], index=1)

    with col_sliders2:
        marital_label = st.selectbox(
            "Marital status",
            list(marital_map.values()),
            key="marital_main"
)
        marital = [k for k, v in marital_map.items() if v == marital_label][0]
        female  = st.selectbox("Gender (1 = male, 2 = female)", [1, 2], index=1)
        age     = st.slider("Age", 18, 90, 42)

   
    user_row = {
        "income": income,
        "educ": educ,
        "parent": parent,
        "marital": marital,
        "female": female,
        "age": age
    }
    user_df = pd.DataFrame([user_row], columns=X_cols)

    
    prob = predict_probability(logit_sk, user_df)
    shap_df = shap_contributions(logit_sk, user_df, baseline, X_cols)
    pred_class = int(logit_sk.predict(user_df)[0])

   
    bar_chart = alt.Chart(shap_df).mark_bar().encode(
        x=alt.X("contribution:Q", title="Contribution to log-odds"),
        y=alt.Y("feature:N", sort="-x", title="Feature"),
        color=alt.condition(
            alt.datum.contribution > 0,
            alt.value("green"),
            alt.value("red")
        ),
        tooltip=[
            alt.Tooltip("feature:N", title="Feature"),
            alt.Tooltip("contribution:Q", title="Contribution")
        ]
    )

    chart_placeholder.altair_chart(bar_chart, use_container_width=True)

    if pred_class == 1:
        main_label = "Likely LinkedIn user"
        main_value = "User"
    else:
        main_label = "Likely NOT a LinkedIn user"
        main_value = "Non-user"

    metric_placeholder.metric(
        main_label,
        main_value,
        help=f"Underlying predicted probability: {prob:.3f}"
)
############
#######TAB 2: Curve explorer
with tab2:
    st.subheader("Curve explorer")

    st.write(
        "Choose a variable for the x-axis. Hover over the curve to see how the "
        "probability of LinkedIn use changes across that variable."
    )

    
    default_context = {
        "income": 5,
        "educ": 4,
        "parent": 2,
        "marital": 1,
        "female": 2,
        "age": 42
    }

    base_row = default_context.copy()
    base_df = pd.DataFrame([base_row], columns=X_cols)

    
    var_labels = {
        "Income": "income",
        "Education": "educ",
        "Parent": "parent",
        "Marital status": "marital",
        "Gender": "female",
        "Age": "age",
    }

    var_choice_label = st.selectbox(
        "Variable to explore on the x axis:",
        list(var_labels.keys()),
        index=5
    )
    var_name = var_labels[var_choice_label]

    
    curve_df = build_curve_for_variable(logit_sk, base_row, var_name, X_cols)

   
    base_prob = predict_probability(logit_sk, base_df)

    curve_df["prob_diff_from_base"] = curve_df["probability"] - base_prob
    curve_df["prob_percent"] = (curve_df["probability"] * 100).round(1)
    curve_df["diff_percent_points"] = (curve_df["prob_diff_from_base"] * 100).round(1)


    nearest = alt.selection_point(
        name="selector",
        fields=[var_name],
        nearest=True,
        on="mousemove",
        empty="none"
    )

    line = alt.Chart(curve_df).mark_line().encode(
        x=alt.X(f"{var_name}:Q", title=var_choice_label),
        y=alt.Y("probability:Q", title="Predicted probability")
    )

    selectors = alt.Chart(curve_df).mark_point().encode(
        x=f"{var_name}:Q",
        opacity=alt.value(0)
    ).add_params(nearest)

    points = line.mark_point(size=100).encode(
        opacity=alt.condition(nearest, alt.value(1), alt.value(0))
    )

    rules = alt.Chart(curve_df).mark_rule(color="gray").encode(
        x=f"{var_name}:Q"
    ).transform_filter(nearest)

    tooltips = line.mark_point(opacity=0).encode(
        x=f"{var_name}:Q",
        y="probability:Q",
        tooltip=[
            alt.Tooltip(f"{var_name}:Q", title=var_choice_label),
            alt.Tooltip("probability:Q", title="Probability", format=".3f"),
            alt.Tooltip("prob_percent:Q", title="Probability (%)"),
            alt.Tooltip("diff_percent_points:Q", title="Difference from default (p.p.)"),
        ]
    ).transform_filter(nearest)

    st.altair_chart(line + selectors + points + rules + tooltips, use_container_width=True)


    
    st.markdown("### Baseline profile for this curve")

    baseline_rows = []

    
    baseline_rows.append({
        "Feature": "Income",
        "Code": base_row["income"],
        "Description": income_map[base_row["income"]]
    })

    #
    baseline_rows.append({
        "Feature": "Education",
        "Code": base_row["educ"],
        "Description": educ_map[base_row["educ"]]
    })

    
    baseline_rows.append({
        "Feature": "Parent status",
        "Code": base_row["parent"],
        "Description": parent_map[base_row["parent"]]
    })

    
    baseline_rows.append({
        "Feature": "Marital status",
        "Code": base_row["marital"],
        "Description": marital_map[base_row["marital"]]
    })

    
    baseline_rows.append({
        "Feature": "Gender",
        "Code": base_row["female"],
        "Description": gender_map[base_row["female"]]
    })

    
    baseline_rows.append({
        "Feature": "Age",
        "Code": base_row["age"],
        "Description": f"{base_row['age']} years old"
    })

    baseline_df = pd.DataFrame(baseline_rows)

    st.table(baseline_df)

############

###### TAB 3: Persona comparison
with tab3:
    st.header("Persona comparison")

    st.write(
        "Adjust two different profiles and compare their predicted probabilities of using LinkedIn."
    )

    colA, colB = st.columns(2)

    
    with colA:
        st.subheader("Persona A")

        income_A = st.slider("Household income category A", 1, 9, 6)
        st.caption(income_map[income_A])
        educ_A   = st.slider("Education (1 to 8) – A", 1, 8, 5)
        st.caption(educ_map[educ_A])
        parent_A = st.selectbox("Parent (1 = parent, 2 = non parent) – A",
        [1, 2], index=1, key="par_A")
        marital_label_A = st.selectbox(
            "Marital status – Persona A",
            list(marital_map.values()),
            key="marital_A"
)
        marital_A = [k for k, v in marital_map.items() if v == marital_label_A][0]
        female_A  = st.selectbox("Gender (1 = male, 2 = female) – A",
        [1, 2], index=1, key="fem_A")
        age_A     = st.slider("Age – A", 18, 90, 35, key="age_A")

    
    with colB:
        st.subheader("Persona B")

        income_B = st.slider("Household income category B", 1, 9, 6)
        st.caption(income_map[income_B])
        educ_B   = st.slider("Education (1 to 8) – B", 1, 8, 6)
        st.caption(educ_map[educ_B])
        parent_B = st.selectbox("Parent (1 = parent, 2 = non parent) – B",
        [1, 2], index=0, key="par_B")
        marital_label_B = st.selectbox(
            "Marital status – Persona B",
            list(marital_map.values()),
            key="marital_B"
)
        marital_B = [k for k, v in marital_map.items() if v == marital_label_B][0]
        female_B  = st.selectbox("Gender (1 = male, 2 = female) – B",
        [1, 2], index=0, key="fem_B")
        age_B     = st.slider("Age – B", 18, 90, 45, key="age_B")

    
    personaA_row = {
        "income": income_A,
        "educ": educ_A,
        "parent": parent_A,
        "marital": marital_A,
        "female": female_A,
        "age": age_A
    }
    personaB_row = {
        "income": income_B,
        "educ": educ_B,
        "parent": parent_B,
        "marital": marital_B,
        "female": female_B,
        "age": age_B
    }

    personaA_df = pd.DataFrame([personaA_row], columns=X_cols)
    personaB_df = pd.DataFrame([personaB_row], columns=X_cols)

    
    prob_A = predict_probability(logit_sk, personaA_df)
    prob_B = predict_probability(logit_sk, personaB_df)

    shap_A = shap_contributions(logit_sk, personaA_df, baseline, X_cols)
    shap_B = shap_contributions(logit_sk, personaB_df, baseline, X_cols)

    
    col_probA, col_probB = st.columns(2)
    with col_probA:
        st.metric("Persona A – predicted probability", f"{prob_A:.3f}")
    with col_probB:
        st.metric("Persona B – predicted probability", f"{prob_B:.3f}")

    st.markdown("---")

    
    shap_A["persona"] = "A"
    shap_B["persona"] = "B"

    
    col_shapA, col_shapB = st.columns(2)

    with col_shapA:
        st.subheader("Feature contributions – Persona A")
        chart_A = alt.Chart(shap_A).mark_bar().encode(
            x=alt.X("contribution:Q", title="Contribution to log-odds"),
            y=alt.Y("feature:N", sort="-x", title="Feature"),
            color=alt.value("#1f77b4"),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("contribution:Q", title="Contribution", format=".3f")
            ]
        )
        st.altair_chart(chart_A, use_container_width=True)

    with col_shapB:
        st.subheader("Feature contributions – Persona B")
        chart_B = alt.Chart(shap_B).mark_bar().encode(
            x=alt.X("contribution:Q", title="Contribution to log-odds"),
            y=alt.Y("feature:N", sort="-x", title="Feature"),
            color=alt.value("#ff7f0e"),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("contribution:Q", title="Contribution", format=".3f")
            ]
        )
        st.altair_chart(chart_B, use_container_width=True)


##########
###### TAB 4 – Model performance (accuracy, confusion matrix, ROC)
with tab4:
    st.header("Model performance on test set")
    st.write(
        "This tab summarizes how well the logistic regression model performs on the "
        "held-out test data. It shows overall metrics, the confusion matrix, and the ROC curve."
    )
    st.markdown("---")

    # 1) Predictions on test set
    y_pred_test = logit_sk.predict(x_test)
    y_prob_test = logit_sk.predict_proba(x_test)[:, 1]

    # 2) Core metrics
    acc  = accuracy_score(y_test, y_pred_test)
    prec = precision_score(y_test, y_pred_test)
    rec  = recall_score(y_test, y_pred_test)
    auc  = roc_auc_score(y_test, y_prob_test)

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Accuracy", f"{acc:.3f}")
    col_m2.metric("Precision", f"{prec:.3f}")
    col_m3.metric("Recall", f"{rec:.3f}")
    col_m4.metric("AUC (ROC)", f"{auc:.3f}")

    st.markdown("---")

    st.subheader("Confusion matrix")

    cm = confusion_matrix(y_test, y_pred_test)

    cm_df = pd.DataFrame(
    cm,
    index=["Actual 0 (Not user)", "Actual 1 (User)"],     
    columns=["Pred 0 (Not user)", "Pred 1 (User)"]      
)

    cm_df = cm_df.loc[
    ["Actual 1 (User)", "Actual 0 (Not user)"],
    ["Pred 1 (User)", "Pred 0 (Not user)"]
]

    cm_long = (
    cm_df
    .reset_index(names="Actual")
    .melt(id_vars="Actual", var_name="Predicted", value_name="Count")
)

    st.write("Visual confusion matrix:")
    heat = (
    alt.Chart(cm_long)
    .mark_rect()
    .encode(
        x=alt.X(
            "Predicted:N",
            title="Predicted",
            sort=["Pred 1 (User)", "Pred 0 (Not user)"]  # force left-to-right
        ),
        y=alt.Y(
            "Actual:N",
            title="Actual",
            sort=["Actual 1 (User)", "Actual 0 (Not user)"]  # force top-to-bottom
        ),
        color=alt.Color("Count:Q", title="Number of cases"),
        tooltip=[
            alt.Tooltip("Actual:N", title="Actual"),
            alt.Tooltip("Predicted:N", title="Predicted"),
            alt.Tooltip("Count:Q", title="Count"),
        ],
    )
    .properties(height=250)
)

    text = (
    alt.Chart(cm_long)
    .mark_text(baseline="middle", fontSize=16)
    .encode(
        x=alt.X(
            "Predicted:N",
            sort=["Pred 1 (User)", "Pred 0 (Not user)"]
        ),
        y=alt.Y(
            "Actual:N",
            sort=["Actual 1 (User)", "Actual 0 (Not user)"]
        ),
        text="Count:Q",
        color=alt.value("black"),
    )
)

    st.altair_chart(heat + text, use_container_width=True)
    st.markdown("---")


    st.subheader("ROC curve")

    fpr, tpr, thresholds = roc_curve(y_test, y_prob_test)
    roc_df = pd.DataFrame({"FPR": fpr, "TPR": tpr})

    roc_chart = (
        alt.Chart(roc_df)
        .mark_line()
        .encode(
            x=alt.X("FPR:Q", title="False Positive Rate"),
            y=alt.Y("TPR:Q", title="True Positive Rate"),
            tooltip=[
                alt.Tooltip("FPR:Q", title="FPR", format=".3f"),
                alt.Tooltip("TPR:Q", title="TPR", format=".3f"),
            ]
        )
        .properties(height=300)
    )

    diag = (
        alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
        .mark_line(strokeDash=[4, 4], color="gray")
        .encode(x="x:Q", y="y:Q")
    )

    st.altair_chart(roc_chart + diag, use_container_width=True)

