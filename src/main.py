import os
import numpy as np

from src.data_parser import parse_data
from src.feature_extraction import extract_mfcc_features, collect_mfcc_components, extract_mfsc_features, aggregate_feature_vector
from src.plots import save_hist, scatter_plot_2d, scatter_first2_features
from src.pca import run_pca_step6
from src.step7 import step_7
from src.step8 import generate_sequences
from src.lstm import LSTM
import torch
import torch.nn as nn
from src.parser import parser, make_scale_fn
from sklearn.model_selection import train_test_split

def main():
    data = parse_data()
    ys = data['samples']
    sr = 16000

    res = list(map(lambda y: extract_mfcc_features(y, sr=sr), ys))

    data_with_feats = data.copy()
    data_with_feats['res'] = res
  
    # AM: 00301
    # αρα n1 = 3 και n2 = 1
    n1 = 3
    n2 = 1

    (n1_f1, n1_f2) = collect_mfcc_components(res, data["digits"], n1)
    (n2_f1, n2_f2) = collect_mfcc_components(res, data["digits"], n2)

    os.makedirs("results", exist_ok=True)

    save_hist(n1_f1, f"mfcc1 for digit {n1}", f"results/hist_mfcc1_digit{n1}.png")
    save_hist(n1_f2, f"mfcc2 for digit {n1}", f"results/hist_mfcc2_digit{n1}.png")
    save_hist(n2_f1, f"mfcc1 for digit {n2}", f"results/hist_mfcc1_digit{n2}.png")
    save_hist(n2_f2, f"mfcc2 for digit {n2}", f"results/hist_mfcc2_digit{n2}.png")

    # εκφώνηση n1
    idx_n1 = data["digits"].index(n1)
    y1 = data["samples"][idx_n1]

    # εκφώνηση n2 από διαφορετικό ομιλιτή σε σχέση με το n1 
    idx_n2 = next(i for i, (d,s) in enumerate(zip(data["digits"], data['speakers'])) if d==n2 and i!=idx_n1)
    y2 = data["samples"][idx_n2]

    mfsc1 = extract_mfsc_features(y1)
    mfsc2 = extract_mfsc_features(y2)

    mfcc1 = extract_mfcc_features(y1)["mfcc"]
    mfcc2 = extract_mfcc_features(y2)["mfcc"]

    scatter_plot_2d(
        mfsc1[0], mfsc1[1],
        f"mfsc for digit {n1}",
        f"results/scatter_mfsc_digit{n1}.png"
    )

    scatter_plot_2d(
        mfsc2[0], mfsc2[1],
        f"mfsc for digit {n2}",
        f"results/scatter_mfsc_digit{n2}.png"
    )

    scatter_plot_2d(
        mfcc1[0], mfcc1[1],
        f"mfcc for digit {n1}",
        f"results/scatter_mfcc_digit{n1}.png"
    )

    scatter_plot_2d(
        mfcc2[0], mfcc2[1],
        f"mfcc for digit {n2}",
        f"results/scatter_mfcc_digit{n2}.png"
    )
  

    # βήμα 5
    vectors = [aggregate_feature_vector(feats) for feats in res]

    X = np.vstack(vectors)
    y = np.array(data["digits"])

    scatter_first2_features(X, y, "results/step5_scatter.png")


    # βήμα 6
    var2, var3 = run_pca_step6(X, y)

    # βήμα 7
    step_7(X, y)

    # βήμα 8
    X_np, Y_np = generate_sequences()

    model = LSTM()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    num_epochs = 200

    X_step8 = torch.from_numpy(X_np).float()
    Y_step8 = torch.from_numpy(Y_np).float()

    for epoch in range(num_epochs):
        optimizer.zero_grad()

        output = model(X_step8).float()

        loss = criterion(output, Y_step8.float())

        loss.backward()
        optimizer.step()

        if epoch % 20 == 0:
            print(f"epoch: {epoch}, loss: {loss.item():.6f}")

    test_out = model(X_step8[:1]).detach().numpy().squeeze()
    print(f"pred cos: {test_out}")
    print(f"true cos: {Y_step8[0].squeeze()}")

    # βήμα 9
    X_train, X_test, y_train, y_test, spk_train, spk_test = parser("recordings")
    scale_fn = make_scale_fn(X_train)
    X_train = scale_fn(X_train)
    X_test = scale_fn(X_test)

    X_train_final, X_val, y_train_final, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=42,
        stratify=y_train
    )





if __name__ == '__main__':
    main()
