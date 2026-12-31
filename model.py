import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import sklearn, platform, time, json

def train():
    X,y=load_digits(return_X_y=True)
    a,b,c,d=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    models={'KNN':KNeighborsClassifier(n_neighbors=5),'Logistic Regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,random_state=42)),'RBF-SVM':make_pipeline(StandardScaler(),SVC(C=10,gamma='scale',probability=True,random_state=42))}
    results={}
    for name,m in models.items():
        t=time.perf_counter();m.fit(a,c);elapsed=time.perf_counter()-t
        pred=m.predict(b)
        results[name]={'accuracy':float(accuracy_score(d,pred)),'macro_f1':float(f1_score(d,pred,average='macro')),'correct':int((d==pred).sum()),'fit_seconds':round(elapsed,4),'confusion':confusion_matrix(d,pred,labels=list(range(10))).tolist()}
    return models,b,d,{'train':len(a),'test':len(b),'models':results,'python':platform.python_version(),'sklearn':sklearn.__version__,'platform':platform.platform()}

if __name__=='__main__':
    print(json.dumps(train()[3],indent=2))
