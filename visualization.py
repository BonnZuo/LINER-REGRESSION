import matplotlib.pyplot as plt

# ===================== Mac 中文正常显示 =====================
plt.rcParams["font.family"] = ["Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

def plot_lambda_accuracy(lambda_list, acc_train_1, acc_val_1, acc_train_2, acc_val_2):
    plt.figure(figsize=(10, 5))
    plt.plot(lambda_list, acc_train_1, "o-", label="1次项-训练集")
    plt.plot(lambda_list, acc_val_1, "s-", label="1次项-验证集")
    plt.plot(lambda_list, acc_train_2, "o--", label="2次项-训练集")
    plt.plot(lambda_list, acc_val_2, "s--", label="2次项-验证集")
    plt.xscale("log")
    plt.xlabel("正则化系数 λ")
    plt.ylabel("准确率")
    plt.title("不同 λ 下训练集与验证集准确率对比")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("lambda_accuracy_curve.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

def visualize_weight(w, title, save_name):
    plt.figure(figsize=(5, 5))
    w_img = w[1:1025].reshape(32, 32)
    plt.imshow(w_img, cmap="gray")
    plt.title(title)
    plt.axis("off")
    plt.savefig(save_name, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()