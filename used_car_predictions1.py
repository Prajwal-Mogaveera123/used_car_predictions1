#!/usr/bin/env python
# coding: utf-8

# ## Step 1 – Understand the Problem
# Question	Answer
# Target (What we predict)	Price – Used car selling price
# Task	Regression – Predicting a continuous numerical value (car price)
# Features (Clues)	Year, Brand/Make, Model, Kilometer, Fuel Type, Transmission, Mileage, Engine, Max Power, Owner, etc.
# Measure	MAE (Mean Absolute Error), RMSE (Root Mean Squared Error) and R² Score
# User	Used car buyers, sellers, car dealers and second-hand car companies

# In[ ]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,classification_report


# ## Step 2 - Load the Data Set

# In[36]:


df1=pd.read_csv("C:\\Users\\Dell\\Desktop\\used_car_prediction\\Dataset\\CAR DETAILS FROM CAR DEKHO.csv")
df1


# In[37]:


df2=pd.read_csv("C:\\Users\\Dell\\Desktop\\used_car_prediction\\Dataset\\Car details v3.csv")
df2


# In[38]:


df3=pd.read_csv("C:\\Users\\Dell\\Desktop\\used_car_prediction\\Dataset\\car details v4.csv")
df3


# In[47]:


df=pd.concat(
    [df1,df2,df3],
    ignore_index=True
)


# In[49]:


df


# ## Step 3 - Explore the Data

# In[56]:


df.info()


# In[58]:


df.isnull().sum()


# In[45]:


df.columns.tolist()


# In[46]:


df.duplicated().sum()


# In[59]:


sns.heatmap(df.isnull(),cbar=False)


# In[50]:


sns.boxplot(x="Price",y="Fuel Tank Capacity",data=df,color='navy')


# In[51]:


sns.heatmap(df.corr(numeric_only=True))


# In[52]:


best_car=df.iloc[df['Price'].idxmax()]
print(best_car)


# In[53]:


top_cars=df.sort_values(
    by="Price",
    ascending=False
).head(20)

print(top_cars[['Make',"Year","Price","Fuel Tank Capacity"]])


# In[54]:


plt.figure(figsize=(12,6))
sns.barplot(
data=top_cars,
x="Price",
y="Make"
)
plt.title("Top 10 Most Expensive Used Cars")
plt.xlabel("selling Price")
plt.ylabel("Car Name")
plt.show()


# In[60]:


sns.histplot(df["Price"],kde=True)


# In[61]:


sns.heatmap(
df.select_dtypes(include="number").corr(),
annot=True,
cmap="coolwarm")


# In[67]:





# In[ ]:




