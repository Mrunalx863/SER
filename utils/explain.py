# utils/explain.py

import shap
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Emotion Labels ────────────────────────────────────────────────────────────
SER_CLASSES = {
    0: 'Angry',
    1: 'Disgust',
    2: 'Fear',
    3: 'Happy',
    4: 'Neutral',
    5: 'Sad',
    6: 'Surprise'
}

# MFCC coefficient names for axis labelling
MFCC_NAMES = [f"MFCC-{i+1}" for i in range(40)]


# ── SER Explainability ────────────────────────────────────────────────────────
def explain_ser(model, X_processed, raw_signal, sample_rate, pred_class, confidence):
    """
    Compute SHAP values for an SER prediction and return:
      - SHAP bar chart  (top MFCC feature importances)
      - Waveform + highlighted important timesteps
      - Narrative summary bullets

    Args:
        model       : Keras LSTM model
        X_processed : np.ndarray of shape (1, 40, 1)
        raw_signal  : np.ndarray — raw audio waveform
        sample_rate : int
        pred_class  : int — predicted emotion index
        confidence  : float — softmax confidence score

    Returns:
        dict with keys: shap_bar_fig, shap_wave_fig, narrative, [error]
    """
    results = {}

    try:
        # Random background for GradientExplainer
        background = np.random.rand(20, 40, 1).astype(np.float32)

        explainer = shap.GradientExplainer(model, background)
        shap_vals = explainer.shap_values(X_processed.astype(np.float32))

        # Safe SHAP extraction
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[pred_class]

        sv = np.squeeze(shap_vals)          # shape: (40,)
        if sv.ndim > 1:
            sv = sv.flatten()

        # ── Bar Chart — Top MFCC Importance ──────────────────────────────────
        top_n   = 20
        indices = np.argsort(np.abs(sv))[-top_n:][::-1]
        vals    = sv[indices]
        colors  = ['#3d8ef0' if v >= 0 else '#e05555' for v in vals]

        fig1, ax1 = plt.subplots(figsize=(10, 5))
        fig1.patch.set_facecolor('#0d1117')
        ax1.set_facecolor('#080c10')
        ax1.barh(range(top_n), vals[::-1], color=colors[::-1])
        ax1.set_yticks(range(top_n))
        ax1.set_yticklabels([MFCC_NAMES[i] for i in indices[::-1]], color='#5a7a96', fontsize=8)
        ax1.tick_params(colors='#5a7a96')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        ax1.spines['left'].set_color('#1e2d3d')
        ax1.spines['bottom'].set_color('#1e2d3d')
        ax1.set_title('Top-20 MFCC Feature Importance (SHAP)',
                      color='#dce8f5', fontsize=11, pad=10)
        ax1.set_xlabel('SHAP Value', color='#5a7a96', fontsize=8)
        ax1.grid(True, color='#111920', linewidth=0.8, linestyle='--')
        plt.tight_layout()
        results['shap_bar_fig'] = fig1

        # ── Waveform + Important Region Overlay ──────────────────────────────
        # Map top MFCC indices to approximate time regions in raw waveform
        top10_mfcc = np.argsort(np.abs(sv))[-10:]
        hop_length  = 512
        fig2, ax2   = plt.subplots(figsize=(12, 4))
        fig2.patch.set_facecolor('#0d1117')
        ax2.set_facecolor('#080c10')
        time_axis = np.linspace(0, len(raw_signal) / sample_rate, len(raw_signal))
        ax2.plot(time_axis, raw_signal, color='#3d8ef0', linewidth=1.0, label='Waveform')
        ax2.fill_between(time_axis, raw_signal, alpha=0.07, color='#3d8ef0')

        # Highlight approximate time frames for top MFCC coefficients
        total_frames = int(np.ceil(len(raw_signal) / hop_length))
        for mfcc_idx in top10_mfcc:
            # Spread across time axis proportionally
            t_center = (mfcc_idx / 40) * (len(raw_signal) / sample_rate)
            ax2.axvline(t_center, color='#e05555', alpha=0.35, linewidth=1.2)

        ax2.set_title('Audio Waveform with Influential MFCC Regions',
                      color='#dce8f5', fontsize=11, pad=10)
        ax2.set_xlabel('Time (s)', color='#5a7a96', fontsize=8)
        ax2.set_ylabel('Amplitude', color='#5a7a96', fontsize=8)
        ax2.tick_params(colors='#5a7a96')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.spines['left'].set_color('#1e2d3d')
        ax2.spines['bottom'].set_color('#1e2d3d')
        ax2.grid(True, color='#111920', linewidth=0.8, linestyle='--')
        plt.tight_layout()
        results['shap_wave_fig'] = fig2

        # ── Narrative ─────────────────────────────────────────────────────────
        peak_idx = int(np.argmax(np.abs(sv)))
        peak_val = float(sv[peak_idx])
        direction = 'supports' if peak_val > 0 else 'opposes'

        results['narrative'] = [
            f"Predicted Emotion: {SER_CLASSES[pred_class]}  ({confidence:.2%} confidence)",
            f"Most influential feature: {MFCC_NAMES[peak_idx]}",
            f"SHAP value: {peak_val:+.4f}  — {direction} predicted class",
            f"Top-3 features: {', '.join(MFCC_NAMES[i] for i in np.argsort(np.abs(sv))[-3:][::-1])}",
        ]

    except Exception as e:
        results['error'] = str(e)

    return results