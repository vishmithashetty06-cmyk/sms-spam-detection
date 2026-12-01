#!/usr/bin/env python
# coding: utf-8

# In[8]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_style("whitegrid")


# df=pd.read_csv("C:\\Users\\Dell\\Downloads\\p19.csv",encoding="latin1")
# df

# In[10]:


df.shape


# In[11]:


df.head()


# In[12]:


df.info()


# In[13]:


df.isnull().sum()


# In[14]:


sns.histplot(df["v1"])


# In[18]:


df["Count"] = df["v2"].astype(str).apply(len)


# In[19]:


plt.figure(figsize=(8,5))

sns.boxplot(data=df, x="v1", y="Count")

plt.title("Spam Project")
plt.xlabel("Message Type")
plt.ylabel("Message Length")

plt.show()


# In[ ]:




