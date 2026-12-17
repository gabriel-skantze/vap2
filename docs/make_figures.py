"""Make the README figures from a Seamless Interaction dialogue.

usage: python make_figures.py DIALOGUE.wav A_transcript.jsonl B_transcript.jsonl OUTDIR [--checkpoint PATH]

The example is interaction V00_S1682_I00001188 of the Seamless Interaction
dataset (Meta, CC BY-NC 4.0; improvised, train split). DIALOGUE.wav is the two
participants' audio as one stereo file: P0789A on the left (speaker A), P0989A
on the right (speaker B). The transcripts are the dataset's published automatic
transcripts with word timings:
https://dl.fbaipublicfiles.com/seamless_interaction/improvised/train/metadata/transcript/V00_S1682_I00001188_<participant>.jsonl

VAP-2 runs from the start of the dialogue, so the excerpt has its real
context; only T0-T1 is plotted. Writes OUTDIR/vap_projection.png and
OUTDIR/vap_example.png.
"""
import argparse
import json
import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from matplotlib.patches import Rectangle

from vap2 import Predictor
from vap2.inference import audio_blocks

T0, T1 = 124.4, 139.6                 # excerpt shown, seconds into the dialogue
MOMENTS = [(127.6, "A pauses after “coming,”"),
           (133.0, "A is saying “understands,”")]
PAUSES = [(127.28, 127.89, "pause:\nA continues"),
          (131.19, 132.03, "pause: B starts “And”,\nbut A continues"),
          (134.07, 134.84, "pause:\nB takes the turn")]

A, B = "#257de0", "#f47230"          # validated categorical slots 1-2
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
EDGES = np.array([0, 0.24, 0.72, 1.44, 2.40])  # bin edges in seconds
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID})


def run(path, checkpoint, until):
    """Stream the dialogue through VAP-2 up to `until` seconds, as `vap2 predict` does.

    Returns the CSV-style rows and the 256-state distribution of every frame.
    """
    model = Predictor(checkpoint, device="cpu")
    probs, step = [], model.model.stream_step

    def capture(*a, **k):
        out = step(*a, **k)
        probs.append(out["logits"].softmax(-1)[0, 0].float().cpu().numpy())
        return out

    model.model.stream_step = capture
    rows = []
    with model.stream() as s:
        for block in audio_blocks(path):
            rows += s.push(block)
            if rows and rows[-1]["end_s"] >= until:
                break
    states = model.model.objective.codebook.decode(torch.arange(256)).cpu().numpy()  # (256, 2, 4)
    return rows, np.stack(probs), states


def segments(path, speaker, merge=0.3):
    """Word-timed transcript -> stretches of speech (gaps < merge joined), within T0-T1."""
    words = [w for line in open(path) if line.strip() for w in json.loads(line)["words"]]
    words = [w for w in words if T0 <= w["start"] < T1]
    out = []
    for w in words:
        if out and w["start"] - out[-1]["end"] < merge:
            out[-1]["end"] = w["end"]; out[-1]["text"] += " " + w["word"]
        else:
            out.append(dict(speaker=speaker, start=w["start"], end=w["end"], text=w["word"]))
    return out


def grid(ax, x0, y0, state, w=1.0, h=0.32, gap=0.06, label=True):
    """Draw one 2x4 projection state: row A on top, B below; filled = active."""
    for spk, (row, col) in enumerate(((1, A), (0, B))):
        y = y0 + row * (h + gap)
        for b in range(4):
            xa, xb = x0 + EDGES[b] / 2.4 * w, x0 + EDGES[b + 1] / 2.4 * w
            on = state[spk, b] > 0.5
            ax.add_patch(Rectangle((xa + 0.006 * w, y), xb - xa - 0.012 * w, h, facecolor=col if on else "white",
                                   edgecolor=col if on else GRID, lw=1))
        if label:
            ax.text(x0 - 0.02, y + h / 2, "AB"[spk], ha="right", va="center", color=INK2)


def frame_at(rows, tm):
    return int(np.argmin([abs(r["end_s"] - tm) for r in rows]))


def fig_projection(rows, probs, states, out):
    fig = plt.figure(figsize=(10, 6.2))
    # --- top: the projection window (schematic) ---
    ax = fig.add_axes([0.04, 0.52, 0.92, 0.44])
    ax.set_xlim(-1.4, 2.75); ax.set_ylim(-0.55, 1.25); ax.axis("off")
    t = np.linspace(-1.2, -0.12, 400)
    rng = np.random.default_rng(1)
    env = np.clip(np.sin((t + 1.2) / 1.2 * np.pi) * 1.2, 0, 1) * (t < -0.3)
    ax.plot(t, 0.57 + 0.17 * env * rng.standard_normal(400) / 2.5, color=A, lw=0.8)
    ax.plot(t, 0.19 + 0 * t, color=B, lw=0.8)
    ax.text(-1.2, 0.95, "Audio so far (both channels)", color=INK2, va="bottom")
    ax.axvline(0, color=INK, lw=1.2, ymin=0.25, ymax=0.97)
    ax.text(0, 1.2, "now", ha="center", va="bottom", fontweight="bold")
    example = np.array([[1, 0, 0, 0], [0, 1, 1, 1]])  # A stops, B takes over: a shift
    grid(ax, 0.05, 0.0, example, w=2.4, h=0.34, gap=0.04, label=False)
    ax.text(-1.27, 0.57, "A", ha="right", va="center", color=INK2)
    ax.text(-1.27, 0.19, "B", ha="right", va="center", color=INK2)
    for e in EDGES:
        ax.text(0.05 + e, -0.08, f"{e:g}", ha="center", va="top", color=INK2, fontsize=9)
    ax.text(2.5, -0.08, "s", va="top", color=INK2, fontsize=9)
    for (a, b, name, desc) in ((0, 0.72, "p_now", "next 0–0.72 s"), (0.72, 2.4, "p_fut", "0.72–2.4 s ahead")):
        y = 0.86
        ax.annotate("", (0.05 + a + 0.01, y), (0.05 + b - 0.01, y),
                    arrowprops=dict(arrowstyle="<->", color=INK, lw=1))
        ax.text(0.05 + (a + b) / 2, y + 0.05, f"{name}: {desc}", ha="center", va="bottom", fontweight="bold")
    ax.text(0.05, -0.32, "One of the 2⁸ = 256 future states: A stops, B starts and keeps talking (a turn shift).\n"
            "Every 80 ms the model outputs a probability for each of the 256 states.",
            va="top", color=INK2)

    # --- bottom: the model's most likely states at two moments of the example ---
    for i, (tm, title) in enumerate(MOMENTS):
        k = frame_at(rows, tm)
        p = probs[k]
        top = np.argsort(p)[::-1][:4]
        ax = fig.add_axes([0.04 + i * 0.49, 0.03, 0.45, 0.40])
        ax.set_xlim(-0.1, 4.6); ax.set_ylim(-0.25, 3.0); ax.axis("off")
        ax.text(-0.1, 2.95, f"{title} ({rows[k]['end_s']:.1f} s)", va="top", fontweight="bold")
        ax.text(-0.1, 2.62, f"p_now(A) = {rows[k]['p_now_0']:.2f}    p_fut(A) = {rows[k]['p_fut_0']:.2f}",
                va="top", color=INK2)
        for j, s in enumerate(top):
            x0 = 0.15 + (j % 2) * 2.3
            y0 = 1.25 - (j // 2) * 1.2
            grid(ax, x0, y0, states[s], w=1.6, h=0.28, gap=0.05)
            ax.text(x0 + 1.7, y0 + 0.3, f"{p[s]:.0%}", va="center")
        ax.text(-0.1, -0.2, f"Four most likely states (of 256); together {p[top].sum():.0%}.",
                color=INK2, va="bottom", fontsize=9)
    fig.savefig(out, dpi=150, facecolor="white")


def fig_example(rows, segs, wav, out):
    t = np.array([r["end_s"] for r in rows])  # each value is available at the end of its frame
    keep = (t >= T0) & (t <= T1)
    info = sf.info(wav)
    audio, sr = sf.read(wav, start=int(T0 * info.samplerate), stop=int(T1 * info.samplerate),
                        dtype="float32", always_2d=True)
    ta = T0 + np.arange(len(audio)) / sr
    fig, ax = plt.subplots(3, 1, figsize=(11, 6.8), sharex=True,
                           gridspec_kw={"height_ratios": [1.6, 1, 1], "hspace": 0.45})
    peak = np.abs(audio).max()
    ax[0].plot(ta, audio[:, 0] / peak + 1.05, color=A, lw=0.3)
    ax[0].plot(ta, audio[:, 1] / peak - 1.05, color=B, lw=0.3)
    ax[0].set_ylim(-2.3, 3.9); ax[0].set_yticks([1.05, -1.05], ["A", "B"])
    chars_per_s = 9  # at this figure width and font size
    for s in segs:
        y = 2.0 if s["speaker"] == "A" else -0.25
        width = max(4, int((min(s["end"], T1) - s["start"]) * chars_per_s))
        text = ("…" if s["start"] - T0 < 0.3 else "") + s["text"]
        ax[0].text(s["start"], y, textwrap.fill(text, width), fontsize=8, color=INK, va="bottom",
                   linespacing=1.1)
    ax[0].set_title("Two people talking, one per channel", loc="left", fontsize=10, color=INK)

    for a, key, title in ((ax[1], "p_now_0", "p_now: who is likely to speak in the next 0.72 s"),
                          (ax[2], "p_fut_0", "p_fut: who is likely to speak 0.72–2.4 s ahead")):
        v = np.array([r[key] for r in rows])[keep]
        tt = t[keep]
        a.fill_between(tt, 0.5, v, where=v >= 0.5, step="pre", color=A, alpha=0.35, lw=0)
        a.fill_between(tt, v, 0.5, where=v < 0.5, step="pre", color=B, alpha=0.35, lw=0)
        a.step(tt, v, where="pre", color=INK, lw=1)
        a.axhline(0.5, color=INK2, lw=0.6, ls=":")
        a.set_ylim(0, 1); a.set_yticks([0, 0.5, 1], ["B", "0.5", "A"])
        a.set_title(title, loc="left", fontsize=10, color=INK)
    for a in ax:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    for a0, a1, lab in PAUSES:
        for a in ax:
            a.axvspan(a0, a1, color="#ececec", zorder=0, lw=0)
        ax[2].text((a0 + a1) / 2, -0.3, lab, ha="center", va="top", fontsize=8.5, color=INK, linespacing=1.1)
    for tm, _ in MOMENTS:
        for a in ax[1:]:
            a.axvline(tm, color=INK2, lw=0.8, ls="--")
    ax[2].set_xlabel("time in the dialogue (s)", labelpad=34)
    ax[2].set_xlim(T0, T1)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav"); ap.add_argument("transcript_a"); ap.add_argument("transcript_b"); ap.add_argument("outdir")
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()
    segs = segments(args.transcript_a, "A") + segments(args.transcript_b, "B")
    rows, probs, states = run(args.wav, args.checkpoint, T1 + 0.1)
    os.makedirs(args.outdir, exist_ok=True)
    fig_projection(rows, probs, states, os.path.join(args.outdir, "vap_projection.png"))
    fig_example(rows, segs, args.wav, os.path.join(args.outdir, "vap_example.png"))
    for tm, title in MOMENTS:
        k = frame_at(rows, tm)
        print(title, {f: round(rows[k][f], 3) for f in ("end_s", "p_now_0", "p_fut_0")})


if __name__ == "__main__":
    main()
