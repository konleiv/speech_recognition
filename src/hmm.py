import numpy as np
from pomegranate.distributions import Normal
from pomegranate.gmm import GeneralMixtureModel
from pomegranate.hmm import DenseHMM
from src.parser import parser
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix
from src.plot_confusion_matrix import plot_confusion_matrix


# TODO: YOUR CODE HERE
# Play with diffrent variations of parameters in your experiments
n_states = 2  # the number of HMM states
n_mixtures = 2  # the number of Gaussians
gmm = True  # whether to use GMM or plain Gaussian
covariance_type = "diag"  # Use diagonal covariange


# Gather data separately for each digit
def gather_in_dic(X, labels, spk):
    dic = {}
    for dig in set(labels):
        x = [X[i] for i in range(len(labels)) if labels[i] == dig]
        lengths = [len(i) for i in x]
        y = [dig for _ in range(len(x))]
        s = [spk[i] for i in range(len(labels)) if labels[i] == dig]
        dic[dig] = (x, lengths, y, s)
    return dic


def create_data():
    X, X_test, y, y_test, spk, spk_test = parser("recordings", n_mfcc=13)

    X_train, X_val, y_train, y_val, spk_train, spk_val = train_test_split(
        X,
        y,
        spk,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    train_dic = gather_in_dic(X_train, y_train, spk_train)
    val_dic = gather_in_dic(X_val, y_val, spk_val)
    test_dic = gather_in_dic(X_test, y_test, spk_test)
    labels = list(set(y_train))

    return train_dic, y_train, val_dic, y_val, test_dic, y_test, labels


def initialize_and_fit_gmm_distributions(X, n_states, n_mixtures):
    dists = []
    for _ in range(n_states):
        distributions = [
            Normal(covariance_type=covariance_type)
            for _ in range(n_mixtures)
        ] 
        a = GeneralMixtureModel(distributions, verbose=True).fit(
            np.concatenate(X)
        )  # Concatenate all frames from all samples into a large matrix
        dists.append(a)
    return dists


def initialize_and_fit_normal_distributions(X, n_states):
    dists = []
    for _ in range(n_states):
        d = Normal(covariance_type=covariance_type).fir(np.concatenate(X))
        dists.append(d)
    return dists


def initialize_transition_matrix(n_states):
    A = np.zeros((n_states, n_states), dtype=np.float32)

    for i in range(n_states):
        if i == n_states - 1:
            A[i, i] = 1.0
        else:
            A[i,i] = 0.5
            A[i,i+1] =0.5
    return A


def initialize_starting_probabilities(n_states):
    start_probs = np.zeros(n_states, dtype=np.float32)
    start_probs[0] = 1.0
    return start_probs


def initialize_end_probabilities(n_states):
    end_probs = np.zeros(n_states, dtype=np.float32)
    end_probs[-1] = 1.0
    return end_probs


def train_single_hmm(X, emission_model, digit, n_states):
    A = initialize_transition_matrix(n_states)
    start_probs = initialize_starting_probabilities(n_states)
    end_probs = initialize_end_probabilities(n_states)
    data = [x.astype(np.float32) for x in X]

    model = DenseHMM(
        distributions=emission_model,
        edges=A,
        starts=start_probs,
        ends=end_probs,
        verbose=True,
    ).fit(data)
    return model


def train_hmms(train_dic, labels):
    hmms = {}  # create one hmm for each digit

    for dig in labels:
        X, _, _, _ = train_dic[dig]
        if gmm:
            emission_model = initialize_and_fit_gmm_distributions(
                X, n_states, n_mixtures
            )
        else:
            emission_model = initialize_and_fit_normal_distributions(
                X, n_states
            )
        hmms[dig] = train_single_hmm(X, emission_model, dig, n_states)
    return hmms


def evaluate(hmms, dic, labels):
    pred, true = [], []
    for dig in labels:
        X, _, _, _ = dic[dig]
        for sample in X:
            ev = [0] * len(labels)
            sample = np.expand_dims(sample, 0)
            for digit, hmm in hmms.items():
                logp = hmm.log_probability(sample)[0]
                ev[digit] = logp

            predicted_digit = int(np.argmax(ev)) 
            pred.append(predicted_digit)
            true.append(dig)
    return pred, true


train_dic, y_train, val_dic, y_val, test_dic, y_test, labels = create_data()
hmms = train_hmms(train_dic, labels)


labels = list(set(y_train))
pred_val, true_val = evaluate(hmms, val_dic, labels)

pred_test, true_test = evaluate(hmms, test_dic, labels)

val_acc = accuracy_score(true_val, pred_val)
test_acc = accuracy_score(true_test, pred_test)

print(f"validation accuracy: {val_acc:.3f}")
print(f"test accuracy: {test_acc:.3f}")

cm_val = confusion_matrix(true_val, pred_val, labels=labels)
cm_test = confusion_matrix(true_test, pred_test, labels=labels)
plt.figure()
plot_confusion_matrix(cm_val, classes=labels, title=f"validation confusion matrix")
plt.figure()
plot_confusion_matrix(cm_test, classes=labels, title=f"test confusion matrix")
plt.savefig("results/hmm_val_cm.png")
