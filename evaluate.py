# -----------------------------------------------------------------------------
# evaluate.py  – figuras n_a 3-16 con paleta profesional
import os, argparse
from math import ceil
import numpy as np, joblib, tensorflow as tf
import matplotlib.pyplot as plt
from cycler import cycler
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve, confusion_matrix,
    ConfusionMatrixDisplay
)

# ---------- paleta corporativa
PALETTE = ['#003f5c', '#58508d', '#bc5090', '#ff6361', '#ffa600']

# ---------- clase dummy para des-pickle
class MaskedStandardScaler:
    def __init__(self): pass
    def fit(self, X): return self
    def transform(self, X): return X
    def fit_transform(self, X): return X

# ---------- estilo IEEE
def set_style(w, h):
    plt.rc('figure', figsize=(w, h))
    plt.rc('font', size=9)
    plt.rc('axes', titlesize=10, labelsize=9, linewidth=1,
           prop_cycle=cycler('color', PALETTE))
    plt.rc('lines', linewidth=1.2)

# ---------- CLI
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--artifacts-dir', default='artifacts')
    p.add_argument('--plot-types', nargs='+',
                   default=['roc','pr','confusion',
                            'fp_hist','dist_hist','dist_violin'])
    p.add_argument('--width',  type=float, default=3.5)
    p.add_argument('--height', type=float, default=2.5)
    p.add_argument('--output-formats', nargs='+',
                   default=['png'], choices=['png','pdf'])
    p.add_argument('--show', action='store_true')
    return p.parse_args()

# ---------- helpers
def save_fig(name, group, args):
    d = os.path.join(args.artifacts_dir, group); os.makedirs(d, exist_ok=True)
    for fmt in args.output_formats:
        plt.savefig(os.path.join(d, f'{name}.{fmt}'),
                    dpi=300, bbox_inches='tight')
    if args.show: plt.show()
    plt.close()

def load_artifacts(d):
    model  = tf.keras.models.load_model(os.path.join(d, 'mallows_nn.h5'))
    scalers = joblib.load(os.path.join(d, 'scalers.pkl'))  # necesita MaskedStandardScaler
    offset  = scalers.get('na_offset', 0)                  # 3 en tu entrenamiento
    Xc   = np.load(os.path.join(d, 'X_cont_test.npy'))
    na_c = np.load(os.path.join(d, 'n_a_test_cat.npy'))    # 0-13
    y    = np.load(os.path.join(d, 'y_test.npy'))
    dist = np.load(os.path.join(d, 'dist_test.npy'))
    return model, Xc, na_c, y, dist, offset

# ---------- plots principales
def plot_roc(y, y_prob, args):
    fpr, tpr, _ = roc_curve(y, y_prob)
    plt.plot(fpr, tpr, color=PALETTE[0], label=f'AUC={roc_auc_score(y, y_prob):.3f}')
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title('ROC Curve'); plt.legend(); plt.tight_layout()
    save_fig('roc_curve', 'roc', args)

def plot_pr(y, y_prob, args):
    prec, rec, _ = precision_recall_curve(y, y_prob)
    plt.plot(rec, prec, color=PALETTE[1], label=f'AP={average_precision_score(y, y_prob):.3f}')
    plt.xlabel('Recall'); plt.ylabel('Precision')
    plt.title('Precision-Recall Curve'); plt.legend(); plt.tight_layout()
    save_fig('pr_curve', 'pr', args)

def plot_confusion(y, y_pred, na_cat, off, args):
    real_na = na_cat + off
    for i in range(0, 16, 2):
        group = [n for n in range(3+i, 3+i+2) if n <= 16]
        if not group:       # evita n_rows = 0
            continue
        rows = ceil(len(group)/2)
        fig, axes = plt.subplots(rows, 2, figsize=(3.5, 4*rows))
        axes = axes.flatten()
        for ax, na in zip(axes, group):
            mask = real_na.ravel() == na
            cm = confusion_matrix(y[mask], y_pred[mask])
            ConfusionMatrixDisplay(cm, display_labels=[0,1]).plot(
                ax=ax, colorbar=False, cmap='Blues')
            ax.set_title(f'n_a = {na}')
            ax.set_xlabel('Predicted'); ax.set_ylabel('True')
        for j in range(len(group), len(axes)):
            axes[j].axis('off')
        plt.tight_layout()
        save_fig(f'conf_matrix_group_{i//2+1}', 'conf_matrices', args)

def plot_fp_hist(y, y_pred, dist, na_cat, off, args):
    real_na = na_cat + off
    for na in range(3, 17):
        vals = dist[(real_na.ravel()==na) & (y==0) & (y_pred==1)]
        if vals.size == 0: continue
        plt.hist(vals, bins=30, color=PALETTE[2], edgecolor='black')
        plt.title(f'False Positives — nₐ = {na}')
        plt.xlabel('Distance'); plt.ylabel('Count'); plt.tight_layout()
        save_fig(f'fp_hist_na_{na}', 'fp_histograms', args)

def plot_dist_hist(y, y_pred, dist, args):
    tn = dist[(y==0)&(y_pred==0)]; fp = dist[(y==0)&(y_pred==1)]
    plt.hist([tn,fp], bins=30, stacked=True,
             label=['TN','FP'], color=[PALETTE[3], PALETTE[2]],
             edgecolor='black')
    plt.xlabel('Distance'); plt.ylabel('Count'); plt.legend()
    plt.title('TN vs FP distances'); plt.tight_layout()
    save_fig('dist_fp_vs_tn_stacked', 'dist_hist', args)

def plot_dist_violin(y, y_pred, dist, args):
    tn = dist[(y==0)&(y_pred==0)]; fp = dist[(y==0)&(y_pred==1)]
    fig, ax = plt.subplots(figsize=(3.5,2.5))
    parts = ax.violinplot([tn, fp], showmeans=True, widths=0.8, showextrema=False)
    for pc, c in zip(parts['bodies'], [PALETTE[3], PALETTE[2]]):
        pc.set_facecolor(c); pc.set_edgecolor('gray'); pc.set_alpha(0.8)
    parts['cmeans'].set_color('black')
    ax.set_xticks([1,2]); ax.set_xticklabels(['TN','FP'])
    ax.set_ylabel('Distance'); ax.set_title('Distance distribution')
    plt.tight_layout(); save_fig('dist_violin_fp_tn', 'dist_violin', args)

# ---------- main
def main():
    args = parse_args(); set_style(args.width, args.height)
    model, Xc, na_cat, y_true, dist, off = load_artifacts(args.artifacts_dir)
    y_prob = model.predict({'n_a_cat': na_cat, 'cont_inp': Xc}, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    print(classification_report(y_true, y_pred, digits=3))
    print(f'ROC-AUC: {roc_auc_score(y_true,y_prob):.4f} | '
          f'PR-AUC:  {average_precision_score(y_true,y_prob):.4f}\\n')

    if 'roc'        in args.plot_types: plot_roc(y_true, y_prob, args)
    if 'pr'         in args.plot_types: plot_pr(y_true, y_prob, args)
    if 'confusion'  in args.plot_types: plot_confusion(y_true, y_pred, na_cat, off, args)
    if 'fp_hist'    in args.plot_types: plot_fp_hist(y_true, y_pred, dist, na_cat, off, args)
    if 'dist_hist'  in args.plot_types: plot_dist_hist(y_true, y_pred, dist, args)
    if 'dist_violin'in args.plot_types: plot_dist_violin(y_true, y_pred, dist, args)

if __name__ == '__main__':
    main()
