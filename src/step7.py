import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.linear_model import LogisticRegression 


def step_7(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.fit_transform(X_test)

    nb = GaussianNB()
    nb.fit(X_train, y_train)
    pred_nb = nb.predict(X_test)
    acc_nb = np.mean(pred_nb == y_test)
    print(f"naive bayes accuracy: {acc_nb}")

    svm = SVC(kernel="rbf")
    svm.fit(X_train, y_train)
    acc_svm = svm.score(X_test, y_test)
    print(f"svm accuracy: {acc_svm}")

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    acc_knn = knn.score(X_test, y_test)
    print(f"knn accuracy: {acc_knn}")

    lr = LogisticRegression(max_iter=2000)
    lr.fit(X_train, y_train)
    acc_lr = lr.score(X_test, y_test)
    print(f"lr accuracy: {acc_lr}")
