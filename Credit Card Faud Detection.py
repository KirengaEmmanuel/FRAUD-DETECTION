#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd


# In[4]:


file1 =("D:\\creditcard.csv")
df= pd.read_csv(file1)
df.head()


# In[5]:


pd.options.display.max_columns =None


# In[6]:


df.head()


# In[7]:


df.tail()


# In[8]:


df.shape


# In[10]:


print("Number of columns:", df.shape[1])
print("Number of rows:", df.shape[0])


# In[11]:


df.info()


# In[13]:


df.isnull().sum()


# In[16]:


from sklearn.preprocessing import StandardScaler


# In[20]:


#transform the amount column into the same scale
sc = StandardScaler()
df['Amount']= sc.fit_transform(pd.DataFrame(df['Amount']))


# In[23]:


df.head()


# In[25]:


#delete the time column
df =df.drop(['Time'], axis=1)


# In[26]:


df.head()


# In[41]:


#Check if there duplicate in the data
df.duplicated().any()


# In[42]:


#remove duplicate
df=df.drop_duplicates()


# In[43]:


df.shape


# In[45]:


df['Class'].value_counts()


# In[51]:


import seaborn as sns
import matplotlib.pyplot as plt
plt.style.use('ggplot')
sns.countplot(df['Class'])
plt.show()


# In[76]:


x= df.drop('Class', axis=1)
y= df['Class']


# In[55]:


from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test= train_test_split(x, y, test_size=0.2, random_state=42)


# In[59]:


import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


# In[63]:


classifier= {
    'Logistic Regresion': LogisticRegression(),
    'Decision tree classifier': DecisionTreeClassifier()
}
for name, clf in classifier.items():
    print(f"\n======{name}======")
    clf.fit(x_train, y_train)
    y_pred= clf.predict(x_test)
    print("\n Acuracy score:", accuracy_score(y_test, y_pred))
    print("\n Precision score:", precision_score(y_test, y_pred))
    print("\n F1 score:", f1_score(y_test, y_pred))
    print("\n Recall score:", recall_score(y_test, y_pred))


# In[64]:


#under sampling
normal =df[df['Class']==0]
fraud =df[df['Class']==1]


# In[65]:


normal.shape


# In[66]:


fraud.shape


# In[67]:


normal_sample=  normal.sample(n=473)


# In[70]:


# we add the normal sample and fraud
new_data= pd.concat([normal_sample, fraud], ignore_index= True)


# In[71]:


new_data.head()


# In[73]:


new_data['Class'].value_counts()


# In[75]:


x= new_data.drop('Class', axis=1)
y= new_data['Class']

x_train, x_test, y_train, y_test= train_test_split(x, y, test_size=0.2, random_state=42)

classifier= {
    'Logistic Regresion': LogisticRegression(),
    'Decision tree classifier': DecisionTreeClassifier()
}
for name, clf in classifier.items():
    print(f"\n======{name}======")
    clf.fit(x_train, y_train)
    y_pred= clf.predict(x_test)
    print("\n Acuracy score:", accuracy_score(y_test, y_pred))
    print("\n Precision score:", precision_score(y_test, y_pred))
    print("\n F1 score:", f1_score(y_test, y_pred))
    print("\n Recall score:", recall_score(y_test, y_pred))


# In[78]:


#Over sampling
x= df.drop('Class', axis=1)
y= df['Class']


# In[79]:


x.shape


# In[80]:


y.shape


# In[81]:


from imblearn.over_sampling import SMOTE
x_res, y_res= SMOTE().fit_resample(x,y)
y_res.value_counts()


# In[101]:


log = LogisticRegression()
log.fit(x_train,y_train)
y_pred= log.predict(x_test)


# In[123]:


p =log.predict([[-0.53341252200504,-0.189733337002305,0.703337366963779,-0.506271240328258,-0.0125456787599659,-0.649616685713792,1.57700625437629,-0.414650407552662,0.486179505267237,-0.915426648905893,-1.04045833522361,-0.0315130540252157,-0.188092900791737,-0.0843164698151014,0.0413334553360658,-0.302620086427415,-0.660376645182784,0.16742993371973,-0.256116871098099,0.382948104875066,0.261057330790975,0.643078437820093,0.376777014169917,0.00879737940024202,-0.473648703898825,-0.818267121041176,-0.00241530880001015,0.0136489143320671,217
]])
print(p)


# In[124]:


p[0]


# In[ ]:




