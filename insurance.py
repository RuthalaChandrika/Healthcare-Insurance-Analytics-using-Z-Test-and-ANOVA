# 🎯 Business Problem
# Insurance companies want to understand:
# Which factors significantly affect medical insurance charges?
# The project analyzes whether:
# smoker status
# BMI groups
# region
# have statistically significant impact on healthcare costs.
# The objective of this project is to analyze healthcare insurance data 
# and identify the major factors influencing medical insurance charges.
# Statistical testing and visualization techniques were used to understand the
# impact of smoking habits, BMI, age, and geographic regions on healthcare expenses.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import f_oneway
from statsmodels.stats.weightstats import ztest
# ============================
# Data Cleaning
# ============================
data=pd.read_csv("insurance.csv")
print(data.columns)
print(data.isnull().sum())
print(data.duplicated().sum())
print(data.dtypes)
print(data.describe())
# ============================
# Exploratory Data Analysis
# ============================  
smokers_avg=data.groupby("smoker")["charges"].mean()
print(smokers_avg)
sns.barplot(x=smokers_avg.index,y=smokers_avg.values,color="orange")
plt.xlabel("smokers")
plt.ylabel("charges")
plt.title("smokers vs charges")
plt.show()
sns.scatterplot(x=data["bmi"],y=data["charges"],hue="smoker",data=data)
plt.show()
sex_smokers = data.groupby(["sex", "smoker"]).size()
print(sex_smokers)
region_charges=data.groupby("region")["charges"].mean().sort_values(ascending=False)
print(region_charges)
sns.barplot(x=region_charges.index,y=region_charges.values,color='green')
plt.xlabel("Region")
plt.ylabel("charges")
plt.title("Region vs charges")
plt.show()
data["bmi_category"]=pd.cut(
                    data["bmi"],
                   bins=[0, 18.5, 25, 30, 100],
                   labels=["Underweight", "Normal", "Overweight", "Obese"]
)
print(data["bmi_category"])
bmi_smokers=data.groupby("bmi_category")["smoker"].count().sort_values(ascending=False)
print(bmi_smokers)
sns.barplot(x=data["bmi_category"],y=data["charges"],color="yellow")
plt.xlabel("bmi_category")
plt.ylabel("charges")
plt.title("bmi_category vs charges")
plt.show()
children_count=data.groupby("children")["smoker"].count()
print(children_count)
age_data=data.groupby("age")["charges"].mean()
print(age_data)
sns.scatterplot(x="age", y="charges", data=data)
plt.title("Age vs Medical Charges")
plt.show()
data["age_category"] = pd.cut(
    data["age"],
    bins=[18, 30, 45, 55, 65],
    labels=["Young Adult", "Adult", "Middle Age", "Senior"]
)
print(data["age_category"])
agecategory_data=data.groupby("age_category")["charges"].mean().sort_values(ascending=False)
print(agecategory_data)
sns.barplot(x=agecategory_data.index,y=agecategory_data.values,color="orange")
plt.xlabel("age_category")
plt.ylabel("charges")
plt.title("age_category vs charges")
plt.show()

sns.histplot(data["charges"],kde=True)
plt.title("Distribution of Medical Charges")
plt.show()
sns.pairplot(
    data,
    hue="smoker"
)
plt.show()
sns.heatmap(data.corr(numeric_only=True), annot=True)
plt.show()
# ============================
# Statistical Testing
# ============================
# Do smokers pay significantly different medical charges?
# Null Hypothesis:Average charges of smokers and non-smokers are equal.
# Alternative Hypothesis:Average charges are significantly different.
no_smoker=data[data["smoker"]=="no"]["charges"]
yes_smoker=data[data["smoker"]=="yes"]["charges"]
print(smokers_avg)
z_stat,p_value=ztest(no_smoker,yes_smoker)
print("z_stat:",z_stat)
print("p_value:",p_value)
alpha=0.05
if p_value<alpha:
    print("reject null hypothesis(significant difference)")
else:
    print("failed to reject null hypothesis,(no significant difference)")
# conclusion:There is a statistically significant difference in medical charges between smokers and non-smokers.

# Do healthcare costs vary across BMI categories?
# Null Hypothesis :Average medical charges are equal across BMI categories.
# Alternative Hypothesis:At least one BMI category has different average charges.
obese=data[data["bmi_category"]=="Obese"]["charges"]
Overweight=data[data["bmi_category"]=="Overweight"]["charges"]
Normal=data[data["bmi_category"]=="Normal"]["charges"]
Underweight=data[data["bmi_category"]=="Underweight"]["charges"]
print(data.groupby("bmi_category")["charges"].mean().sort_values(ascending=False))
f_stat,p_value=f_oneway(obese,Overweight,Normal,Underweight)
print("f_stat:",f_stat)
print("p_value:",p_value)
alpha=0.05
if p_value<alpha:
    print("reject null hypothesis(significant difference)")
else:
    print("failed to reject null hypothesis,(no significant difference)")
# conclusion:There is a statistically significant difference in healthcare charges across BMI categories.

# Do insurance charges differ across age groups
# Null Hypothesis :Average medical charges are equal across age groups.
# Alternative Hypothesis:At least one age groups has different average charges.
senior=data[data["age_category"]=="Senior"]["charges"]
Middle_Age=data[data["age_category"]=="Middle Age"]["charges"]
Adult=data[data["age_category"]=="Adult"]["charges"]
Young_Adult=data[data["age_category"]=="Young Adult"]["charges"]
print(agecategory_data)
f_stat,p_value=f_oneway(senior,Middle_Age,Adult,Young_Adult)
print("f_stat:",f_stat)
print("p_value:",p_value)
alpha=0.05
if p_value<alpha:
    print("reject null hypothesis(significant difference)")
else:
    print("failed to reject null hypothesis,(no significant difference)")
# conclusion:There is a statistically significant difference in medical insurance charges across age groups.


# Do different regions have significantly different medical charges
# Null Hypothesis :Average medical charges are equal different regions.
# Alternative Hypothesis:At least one region has different average charges.
southeast=data[data["region"]=="southeast"]["charges"]
northeast=data[data["region"]=="northeast"]["charges"]
northwest=data[data["region"]=="northwest"]["charges"]
southwest=data[data["region"]=="southwest"]["charges"]
print(region_charges)
f_stat,p_value=f_oneway(southeast,northeast,northwest,southwest)
print("f_stat:",f_stat)
print("p_value:",p_value)
alpha=0.05
if p_value<alpha:
    print("reject null hypothesis(significant difference)")
else:
    print("failed to reject null hypothesis,(no significant difference)")
# conclusion:There is a statistically significant difference in medical insurance charges across regions.

print("\nBusiness Insights:")
print("1. Smokers incur significantly higher medical charges.")
print("2. Obese individuals tend to have higher healthcare expenses.")
print("3. Medical costs increase with age.")
print("4. Regional impact exists but is weaker compared to smoking and BMI.")

# ============================
# Outlier Analysis
# ============================
sns.boxplot(x=data["charges"])
plt.title("Outlier Detection for Charges")
plt.show()
q1 = data["charges"].quantile(0.25)
q3 = data["charges"].quantile(0.75)
IQR = q3 - q1
lower_bound = q1 - 1.5 * IQR
upper_bound = q3 + 1.5 * IQR
outliers = data[
    (data["charges"] < lower_bound) |
    (data["charges"] > upper_bound)
]
print("Number of outliers:", outliers.shape[0])
