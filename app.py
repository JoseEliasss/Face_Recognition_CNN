#  FACE RECOGNITION SYSTEM
#  Requirements: pip install -r requirements.txt
#  Run: python app.py
#
#  Extra requirement for keeping video audio:
#  pip install moviepy

import gradio as gr
import numpy as np
import torch
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from facenet_pytorch import MTCNN, InceptionResnetV1
import os
import cv2
import tempfile
import collections
import shutil
import database as db

# MoviePy import: supports both newer and older MoviePy installs
try:
    from moviepy import VideoFileClip
except Exception:
    from moviepy.editor import VideoFileClip

# Import all settings from config
from config import (
    DEVICE, MODEL_PATH, LABELS_PATH,
    DEFAULT_TOP_K, MAX_TOP_K,
    FACE_MARGIN, MIN_FACE_SIZE, DETECT_THRESH,
    SERVER_NAME, SERVER_PORT, SHARE,
    DARK_BG, PANEL_BG, NEON_GREEN, NEON_BLUE,
    NEON_PINK, TEXT_COLOR, FACE_COLORS
)


# STARTUP

print(f"\n{'='*50}")
print("  FACE RECOGNITION SYSTEM — Loading...")
print(f"{'='*50}")
print(f"  Device  : {DEVICE}")

mtcnn = MTCNN(
    image_size=160,
    margin=FACE_MARGIN,
    keep_all=True,
    min_face_size=MIN_FACE_SIZE,
    thresholds=[0.6, 0.7, 0.7],
    device=DEVICE
)

resnet = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)
for p in resnet.parameters():
    p.requires_grad = False

model     = joblib.load(MODEL_PATH)
idx2label = list(np.load(LABELS_PATH, allow_pickle=True))

print(f"  Classes : {len(idx2label)} identities")
print(f"  Model   : {MODEL_PATH}")
db.init_db()
print(f"{'='*50}\n")


# PREDICTION ENGINE

def run_recognition(pil_img, top_k=DEFAULT_TOP_K, min_identity_conf=0, source_type="image"):
    """
    Full pipeline: PIL image -> detect faces -> embed -> classify.
    Returns annotated image + per-face result list.

    min_identity_conf:
        Minimum classifier confidence percentage required before drawing/returning a face.
        Example: 40 means only draw faces recognized with >= 40% confidence.
    """
    if pil_img is None:
        return None, None, "No image provided."

    img_rgb = pil_img.convert("RGB")

    # Detect all faces
    boxes, probs = mtcnn.detect(img_rgb)

    if boxes is None or len(boxes) == 0:
        return pil_img, None, "No faces detected. Try a clearer image."

    # Filter low confidence detections from MTCNN
    valid = [(b, p) for b, p in zip(boxes, probs) if p >= DETECT_THRESH]
    if not valid:
        return pil_img, None, "Faces found but detection confidence too low."

    boxes, probs = zip(*valid)

    # Draw only recognized faces on image
    annotated = img_rgb.copy()
    draw      = ImageDraw.Draw(annotated)
    face_results = []

    for i, (box, prob) in enumerate(zip(boxes, probs)):
        x1, y1, x2, y2 = [int(v) for v in box]
        color = FACE_COLORS[i % len(FACE_COLORS)]

        # Crop face with margin
        fx1 = max(0, x1 - FACE_MARGIN)
        fy1 = max(0, y1 - FACE_MARGIN)
        fx2 = min(img_rgb.width,  x2 + FACE_MARGIN)
        fy2 = min(img_rgb.height, y2 + FACE_MARGIN)
        face_crop = img_rgb.crop((fx1, fy1, fx2, fy2))

        # Extract embedding
        with torch.no_grad():
            face_tensor = mtcnn(face_crop)
            if face_tensor is None:
                continue

            if face_tensor.dim() == 3:
                face_tensor = face_tensor.unsqueeze(0)

            face_tensor = face_tensor[0:1].to(DEVICE)
            embedding   = resnet(face_tensor).cpu().numpy()

        # Classify
        proba     = model.predict_proba(embedding)[0]
        top_idx   = np.argsort(proba)[::-1][:top_k]
        top_names = [idx2label[j].replace("_", " ") for j in top_idx]
        top_confs = [float(proba[j]) * 100 for j in top_idx]

        # IMPORTANT:
        # Do not draw or count this face unless the identity confidence is high enough.
        if top_confs[0] < min_identity_conf:
            continue

        # Draw bounding box only after recognition confidence passes threshold

        # Glow effect
        for thickness, alpha in [(8, 40), (5, 80), (2, 180), (1, 255)]:
            draw.rectangle([x1, y1, x2, y2], outline=color, width=thickness)

        # Corner brackets, cyberpunk HUD style
        bracket = 20
        for (cx, cy, sx, sy) in [
            (x1, y1,  1,  1), (x2, y1, -1,  1),
            (x1, y2,  1, -1), (x2, y2, -1, -1)
        ]:
            draw.line([cx, cy, cx + sx*bracket, cy], fill=color, width=3)
            draw.line([cx, cy, cx, cy + sy*bracket], fill=color, width=3)

        # Face number label
        draw.rectangle([x1, y1-24, x1+28, y1], fill=color)
        draw.text((x1+4, y1-22), f"#{len(face_results)+1}", fill="#000000")

        face_results.append({
            "face_num"    : len(face_results) + 1,
            "color"       : color,
            "detect_conf" : float(prob) * 100,
            "crop"        : face_crop,
            "top_names"   : top_names,
            "top_confs"   : top_confs,
            "best_name"   : top_names[0],
            "best_conf"   : top_confs[0],
        })

        db.save_prediction(
            face_crop=face_crop,
            person_name=top_names[0],
            confidence=top_confs[0],
            detection_confidence=float(prob) * 100,
            source_type=source_type,
        )

    if not face_results:
        return annotated, None, "Faces detected, but none matched above the recognition confidence threshold."

    return annotated, face_results, f"  {len(face_results)} recognized face(s)"


# VIDEO AUDIO HELPER

def add_original_audio_to_annotated_video(original_video_path, silent_annotated_path):
    """
    OpenCV writes video frames only, so the annotated file has no audio.
    This function copies the original video's audio onto the annotated video.
    """
    final_path = tempfile.mktemp(suffix="_annotated_audio.mp4")

    original = None
    annotated_clip = None

    try:
        original = VideoFileClip(original_video_path)
        annotated_clip = VideoFileClip(silent_annotated_path)

        if original.audio is not None:
            annotated_clip = annotated_clip.with_audio(original.audio)

        annotated_clip.write_videofile(
            final_path,
            codec="libx264",
            audio_codec="aac",
            logger=None
        )

        return final_path

    except Exception as e:
        print("Audio merge failed. Returning silent annotated video.")
        print("Error:", e)
        return silent_annotated_path

    finally:
        try:
            if original is not None:
                original.close()
        except Exception:
            pass

        try:
            if annotated_clip is not None:
                annotated_clip.close()
        except Exception:
            pass


# VIDEO PROCESSING

def process_video(video_path, top_k, frame_interval, min_confidence, progress=gr.Progress()):
    """
    Extract frames from video, run face recognition on sampled frames,
    draw boxes only on recognized faces, then restore original audio.

    Returns: annotated video path, summary chart, markdown report.
    """
    if video_path is None:
        return None, None, "### Please upload a video first."

    # Copy video to avoid Windows permission issues
    safe_path = tempfile.mktemp(suffix=".mp4")
    shutil.copy2(video_path, safe_path)
    video_path = safe_path

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, None, "### Could not open video file."

    fps          = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration     = total_frames / fps if fps else 0

    # OpenCV output video is silent for now.
    silent_out_path = tempfile.mktemp(suffix="_annotated_silent.mp4")
    fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
    out      = cv2.VideoWriter(silent_out_path, fourcc, fps, (width, height))

    # Tracking
    person_appearances = collections.defaultdict(list)
    frame_detections   = []
    sample_crops       = {}

    frame_idx = 0
    processed = 0
    step      = max(1, int(fps * frame_interval))

    progress(0, desc="Analyzing video...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_idx / fps

        if frame_idx % step == 0:
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            # min_identity_conf makes boxes appear only on recognized faces.
            annotated, face_results, _ = run_recognition(
                pil_img,
                int(top_k),
                min_identity_conf=min_confidence,
                source_type="video",
            )

            if face_results:
                names_this_frame = []

                for r in face_results:
                    name = r["best_name"]
                    names_this_frame.append(name)
                    person_appearances[name].append(timestamp)

                    if name not in sample_crops:
                        sample_crops[name] = r["crop"]

                frame_detections.append((timestamp, names_this_frame))

                annotated_bgr = cv2.cvtColor(np.array(annotated), cv2.COLOR_RGB2BGR)
                out.write(annotated_bgr)
                processed += 1
            else:
                # No recognized face above threshold in this sampled frame.
                # Write the original frame with no boxes.
                out.write(frame)

            progress(min(frame_idx / max(total_frames, 1), 0.99), desc=f"Processing frame {frame_idx}...")
        else:
            # Unsampled frames stay original.
            out.write(frame)

        frame_idx += 1

    cap.release()
    out.release()

    # Restore the original audio track.
    out_path = add_original_audio_to_annotated_video(video_path, silent_out_path)

    if not person_appearances:
        return out_path, None, "### No recognized faces above the confidence threshold were found in the video."

    fig    = make_video_summary_chart(person_appearances, duration, sample_crops)
    report = build_video_report(person_appearances, duration, frame_detections)

    return out_path, fig, report


def make_video_summary_chart(person_appearances, duration, sample_crops):
    """Timeline chart showing when each person appears."""
    people  = sorted(person_appearances.keys(), key=lambda n: len(person_appearances[n]), reverse=True)
    n       = len(people)

    fig_h = max(4, 1.2 * n + 2)
    fig, axes = plt.subplots(2, 1, figsize=(12, fig_h + 3),
                              gridspec_kw={"height_ratios": [fig_h, 3]},
                              facecolor=DARK_BG)

    # Timeline
    ax = axes[0]
    ax.set_facecolor(PANEL_BG)

    for i, name in enumerate(people):
        times  = person_appearances[name]
        color  = FACE_COLORS[i % len(FACE_COLORS)]
        count  = len(times)

        # Draw appearance dots on timeline
        ax.scatter(times, [i] * len(times), color=color, s=40, zorder=3, alpha=0.8)

        # Draw segments between nearby appearances
        times_sorted = sorted(times)
        for j in range(len(times_sorted) - 1):
            if times_sorted[j+1] - times_sorted[j] < 3:
                ax.plot([times_sorted[j], times_sorted[j+1]], [i, i],
                        color=color, linewidth=3, alpha=0.5, zorder=2)

        ax.text(-0.5, i, f"{name} ({count}×)", ha="right", va="center",
                color=color, fontsize=9, fontfamily="monospace",
                transform=ax.get_yaxis_transform())

    ax.set_xlim(-1, duration + 1)
    ax.set_ylim(-0.8, n - 0.2)
    ax.set_xlabel("Time (seconds)", color=TEXT_COLOR, fontsize=10)
    ax.set_title("PERSON DETECTION TIMELINE", color=NEON_GREEN,
                 fontsize=12, fontweight="bold", fontfamily="monospace", pad=10)
    ax.set_yticks([])
    ax.tick_params(colors=TEXT_COLOR)
    ax.spines[:].set_color("#1A3050")
    ax.set_facecolor(PANEL_BG)
    ax.grid(axis="x", color="#1A3050", linewidth=0.8, alpha=0.5)

    # Bar chart: appearance count
    ax2 = axes[1]
    ax2.set_facecolor(PANEL_BG)
    colors = [FACE_COLORS[i % len(FACE_COLORS)] for i in range(n)]
    counts = [len(person_appearances[p]) for p in people]
    bars   = ax2.barh(range(n), counts, color=colors, edgecolor=DARK_BG, linewidth=1)

    for bar, count in zip(bars, counts):
        ax2.text(count + 0.3, bar.get_y() + bar.get_height()/2,
                 str(count), va="center", color=TEXT_COLOR, fontsize=9, fontfamily="monospace")

    ax2.set_yticks(range(n))
    ax2.set_yticklabels([p.split()[-1] for p in people], color=TEXT_COLOR,
                         fontsize=9, fontfamily="monospace")
    ax2.set_xlabel("Detections", color=TEXT_COLOR, fontsize=10)
    ax2.set_title("DETECTION COUNT PER PERSON", color=NEON_BLUE,
                  fontsize=11, fontweight="bold", fontfamily="monospace", pad=8)
    ax2.tick_params(colors=TEXT_COLOR)
    ax2.spines[:].set_color("#1A3050")

    plt.tight_layout(pad=1.5)
    return fig


def build_video_report(person_appearances, duration, frame_detections):
    """Build markdown summary of video recognition results."""
    people  = sorted(person_appearances.keys(), key=lambda n: len(person_appearances[n]), reverse=True)
    lines   = ["## Video Recognition Report\n"]
    lines.append(f"**Duration:** {duration:.1f}s &nbsp;|&nbsp; "
                 f"**Unique identities:** {len(people)}\n")
    lines.append("---")

    for name in people:
        times  = sorted(person_appearances[name])
        count  = len(times)
        first  = times[0]
        last   = times[-1]
        pct    = count / max(len(frame_detections), 1) * 100

        bar = "█" * min(int(pct / 10), 10) + "░" * (10 - min(int(pct / 10), 10))
        lines.append(
            f"### {name}\n"
            f"**Detections:** `{count}`  \n"
            f"**First seen:** `{first:.1f}s`  &nbsp; **Last seen:** `{last:.1f}s`  \n"
            f"**Presence:** `{bar}` {pct:.1f}% of sampled frames\n"
        )
        lines.append("---")

    return "\n".join(lines)


# CHART GENERATORS

def make_confidence_chart(face_results):
    """Horizontal bar chart — top-K confidence per face."""
    if not face_results:
        return None

    n_faces = len(face_results)
    fig, axes = plt.subplots(1, n_faces, figsize=(7 * n_faces, 5), facecolor=DARK_BG)
    if n_faces == 1:
        axes = [axes]

    for ax, result in zip(axes, face_results):
        names = result["top_names"]
        confs = result["top_confs"]
        color = result["color"]

        bar_colors = [color if i == 0 else "#1A2744" for i in range(len(names))]

        bars = ax.barh(
            range(len(names))[::-1],
            confs,
            color=bar_colors,
            edgecolor=DARK_BG,
            linewidth=1.5,
            height=0.65
        )

        for bar, conf in zip(bars, confs):
            ax.text(
                min(conf + 1.5, 97), bar.get_y() + bar.get_height()/2,
                f"{conf:.1f}%",
                va="center", ha="left",
                color=TEXT_COLOR, fontsize=10,
                fontweight="bold" if conf == confs[0] else "normal",
                fontfamily="monospace"
            )

        ax.set_yticks(range(len(names))[::-1])
        ax.set_yticklabels(names, color=TEXT_COLOR, fontsize=10, fontfamily="monospace")
        ax.set_xlim(0, 110)
        ax.set_xlabel("Confidence %", color=TEXT_COLOR, fontsize=10, labelpad=8)
        ax.set_title(
            f"FACE #{result['face_num']}  —  {result['best_name'].upper()}",
            color=color, fontsize=12, fontweight="bold",
            pad=14, fontfamily="monospace"
        )
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors=TEXT_COLOR, labelsize=9)
        ax.spines[:].set_color("#1A3050")
        ax.axvline(50, color=NEON_PINK, linestyle="--", linewidth=0.8, alpha=0.5)

        ax.text(
            0.98, 0.02,
            f"Detection: {result['detect_conf']:.1f}%",
            transform=ax.transAxes,
            ha="right", va="bottom",
            color="#888888", fontsize=8,
            fontfamily="monospace"
        )

    fig.suptitle(
        "NEURAL FACE RECOGNITION  —  CONFIDENCE ANALYSIS",
        color=NEON_GREEN, fontsize=13, fontweight="bold",
        fontfamily="monospace", y=1.02
    )
    plt.tight_layout()
    return fig


def make_radar_chart(face_results):
    if not face_results:
        return None

    fig = plt.figure(figsize=(6 * len(face_results), 5), facecolor=DARK_BG)

    for fi, result in enumerate(face_results):
        ax = fig.add_subplot(
            1, len(face_results), fi + 1,
            polar=True, facecolor=PANEL_BG
        )
        names = result["top_names"][:5]
        confs = result["top_confs"][:5]
        N     = len(names)

        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]
        vals   = confs + confs[:1]

        ax.fill(angles, vals, alpha=0.25, color=result["color"])
        ax.plot(angles, vals, color=result["color"], linewidth=2, linestyle="solid")
        ax.scatter(angles[:-1], confs, color=result["color"], s=60, zorder=5)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(
            [n.split()[-1] for n in names],
            color=TEXT_COLOR, fontsize=9, fontfamily="monospace"
        )
        ax.set_ylim(0, 100)
        ax.set_yticks([25, 50, 75, 100])
        ax.set_yticklabels(["25", "50", "75", "100"], color="#555555", fontsize=7)
        ax.grid(color="#1A3050", linewidth=0.8)
        ax.spines["polar"].set_color("#1A3050")
        ax.set_title(
            f"FACE #{result['face_num']}",
            color=result["color"], fontsize=11,
            fontweight="bold", pad=16, fontfamily="monospace"
        )

    fig.suptitle(
        "IDENTITY CONFIDENCE RADAR",
        color=NEON_BLUE, fontsize=13,
        fontweight="bold", fontfamily="monospace"
    )
    plt.tight_layout()
    return fig


def make_face_strip(face_results):
    if not face_results:
        return None

    n = len(face_results)
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 4), facecolor=DARK_BG)
    if n == 1:
        axes = [axes]

    for ax, result in zip(axes, face_results):
        crop = result["crop"].resize((180, 180))
        ax.imshow(crop)
        ax.set_title(
            f"#{result['face_num']}  {result['best_name']}\n"
            f"{result['best_conf']:.1f}% confidence",
            color=result["color"], fontsize=9,
            fontweight="bold", fontfamily="monospace"
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(result["color"])
            spine.set_linewidth(3)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor(PANEL_BG)

    fig.suptitle(
        "DETECTED FACES",
        color=NEON_GREEN, fontsize=12,
        fontweight="bold", fontfamily="monospace"
    )
    plt.tight_layout()
    return fig


# GRADIO HANDLERS

def process_image(image, top_k_slider):
    if image is None:
        return (None, None, None, None, "### Please upload an image first.")

    pil_img = Image.fromarray(image).convert("RGB")

    # For images, min_identity_conf stays 0, so the image tab behaves like before.
    annotated, face_results, status = run_recognition(
        pil_img,
        int(top_k_slider),
        min_identity_conf=0
    )

    if not face_results:
        return (np.array(annotated), None, None, None, f"### {status}")

    conf_fig  = make_confidence_chart(face_results)
    radar_fig = make_radar_chart(face_results)
    strip_fig = make_face_strip(face_results)

    summary_lines = ["## Recognition Results\n"]
    summary_lines.append(f"**{len(face_results)} face(s) detected**\n")
    summary_lines.append("---")

    for r in face_results:
        bar = "█" * int(r["best_conf"] / 10) + "░" * (10 - int(r["best_conf"] / 10))
        summary_lines.append(
            f"### Face #{r['face_num']}\n"
            f"**Best match:** `{r['best_name']}`  \n"
            f"**Confidence:** `{bar}` {r['best_conf']:.1f}%  \n"
            f"**Detection score:** {r['detect_conf']:.1f}%\n"
        )
        summary_lines.append("**Top candidates:**")
        for name, conf in zip(r["top_names"][:4], r["top_confs"][:4]):
            marker = "▶" if conf == r["top_confs"][0] else "  "
            summary_lines.append(f"- {marker} `{name}` — {conf:.2f}%")
        summary_lines.append("---")

    return (
        np.array(annotated),
        conf_fig,
        radar_fig,
        strip_fig,
        "\n".join(summary_lines)
    )


def handle_click(image, top_k):
    ann, conf, radar, strip, summary = process_image(image, top_k)
    status_html = (
        '<div class="status-bar">  Processing complete</div>'
        if conf is not None else
        '<div class="status-bar" style="border-color:#FF4D6D;color:#FF4D6D;">'
        '  No faces detected</div>'
    )
    return ann, conf, radar, strip, summary, status_html


def handle_video_click(video, top_k, frame_interval, min_conf, progress=gr.Progress()):
    if video is None:
        status = '<div class="status-bar" style="border-color:#FF4D6D;color:#FF4D6D;">  No video uploaded</div>'
        return None, None, "### Please upload a video first.", status

    out_video, chart, report = process_video(video, top_k, frame_interval, min_conf, progress)
    status = (
        '<div class="status-bar">  Video analysis complete</div>'
        if chart is not None else
        '<div class="status-bar" style="border-color:#FF4D6D;color:#FF4D6D;">  No recognized faces in video</div>'
    )
    return out_video, chart, report, status


# HISTORY HANDLERS

def handle_table_select(evt: gr.SelectData, shown_ids_list, person_filter):
    # Column 5 is the "🗑 Delete" column — only act on that column
    if evt.index and len(evt.index) == 2 and evt.index[1] == 5:
        row_idx = evt.index[0]
        if 0 <= row_idx < len(shown_ids_list):
            db.delete_record(shown_ids_list[row_idx])
    return load_history(person_filter or "All")


def handle_delete_person(person_name):
    if person_name and person_name != "All":
        db.delete_person(person_name)
    return load_history("All")


def handle_clear_all():
    db.delete_all()
    return load_history("All")


def load_history(person_filter="All"):
    stats   = db.get_stats()
    persons = db.get_all_persons()
    choices = ["All"] + [p["person_name"] for p in persons]
    preds   = db.get_predictions(person_filter, limit=60)

    top_persons = "  ".join(
        f"`{p['person_name']}` ({p['count']})" for p in persons[:8]
    ) or "*none yet*"
    stats_md = (
        f"**Total stored:** `{stats['total_predictions']}`  |  "
        f"**Unique persons:** `{stats['unique_persons']}`\n\n{top_persons}"
    )

    gallery = [
        (p["image_path"], f"{p['person_name']} · {p['confidence']:.1f}%")
        for p in preds if os.path.exists(p["image_path"])
    ]

    record_ids = []
    table_data = []
    for i, p in enumerate(preds[:30], 1):
        record_ids.append(p["id"])
        table_data.append([
            i,
            p["person_name"],
            f"{p['confidence']:.1f}%",
            p["source_type"],
            p["created_at"][:19],
            "🗑 Delete",
        ])

    return stats_md, gallery, table_data, gr.Dropdown(choices=choices, value=person_filter), record_ids


# GRADIO UI

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap');

* { font-family: 'Rajdhani', sans-serif !important; }
code, .monospace { font-family: 'Share Tech Mono', monospace !important; }

body, .gradio-container {
    background: #050D1A !important;
    color: #E8F4FD !important;
}
.app-header {
    background: linear-gradient(135deg, #050D1A 0%, #0A1F3C 50%, #050D1A 100%);
    border-bottom: 1px solid #00FFB222;
    padding: 32px 40px 24px;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.app-header::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background:
        repeating-linear-gradient(90deg, transparent, transparent 60px, #00FFB208 60px, #00FFB208 61px),
        repeating-linear-gradient(0deg,  transparent, transparent 60px, #00FFB208 60px, #00FFB208 61px);
    pointer-events: none;
}
.app-title {
    font-size: 2.8rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.15em !important;
    color: #00FFB2 !important;
    text-shadow: 0 0 30px #00FFB255, 0 0 60px #00FFB222 !important;
    margin: 0 !important;
}
.app-subtitle {
    color: #4A8FA8 !important;
    font-size: 1rem !important;
    letter-spacing: 0.3em !important;
    text-transform: uppercase !important;
    margin-top: 6px !important;
}
.panel {
    background: #0D1526 !important;
    border: 1px solid #1A3050 !important;
    border-radius: 8px !important;
}
.upload-box {
    border: 2px dashed #00FFB255 !important;
    border-radius: 8px !important;
    background: #080F1D !important;
    transition: border-color 0.3s !important;
}
.upload-box:hover { border-color: #00FFB2 !important; }
button.primary-btn, .gr-button-primary {
    background: linear-gradient(135deg, #00FFB2, #00B4D8) !important;
    color: #050D1A !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 0.12em !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 12px 32px !important;
    cursor: pointer !important;
    text-transform: uppercase !important;
    transition: all 0.2s !important;
    box-shadow: 0 0 20px #00FFB233 !important;
}
button.primary-btn:hover {
    box-shadow: 0 0 35px #00FFB266 !important;
    transform: translateY(-1px) !important;
}
input[type=range] { accent-color: #00FFB2 !important; }
.tab-nav button {
    color: #4A8FA8 !important;
    background: transparent !important;
    border-bottom: 2px solid transparent !important;
    font-weight: 600 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    font-size: 0.85rem !important;
}
.tab-nav button.selected {
    color: #00FFB2 !important;
    border-bottom-color: #00FFB2 !important;
}
.results-md {
    background: #080F1D !important;
    border: 1px solid #1A3050 !important;
    border-radius: 8px !important;
    padding: 20px !important;
    font-family: 'Share Tech Mono', monospace !important;
}
.results-md h2 { color: #00FFB2 !important; }
.results-md h3 { color: #00B4D8 !important; }
.results-md code { color: #FFD60A !important; background: #0A1F3C !important; }
.status-bar {
    background: #0A1F3C !important;
    border-left: 3px solid #00FFB2 !important;
    padding: 8px 16px !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.85rem !important;
    color: #00FFB2 !important;
}
img { border-radius: 6px !important; }
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #050D1A; }
::-webkit-scrollbar-thumb { background: #1A3050; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #00FFB255; }

/* History table */
.hist-table-wrap {
    background: #080F1D;
    border: 1px solid #1A3050;
    border-radius: 8px;
    overflow: hidden;
    margin-top: 4px;
}
.hist-table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.82rem;
}
.hist-table th {
    background: #0A1F3C;
    color: #00FFB2;
    padding: 10px 14px;
    text-align: left;
    border-bottom: 1px solid #1A3050;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    font-size: 0.74rem;
}
.hist-table td {
    padding: 9px 14px;
    border-bottom: 1px solid #0D1A2E;
    color: #E8F4FD;
    vertical-align: middle;
}
.hist-table tr:last-child td { border-bottom: none; }
.hist-table tr:hover td { background: #0A1F3C55; }
.delete-row-btn {
    background: transparent !important;
    border: 1px solid #FF4D6D66 !important;
    color: #FF4D6D !important;
    border-radius: 4px !important;
    padding: 3px 10px !important;
    cursor: pointer !important;
    font-size: 0.78rem !important;
    font-family: 'Share Tech Mono', monospace !important;
    transition: all 0.2s !important;
    white-space: nowrap !important;
}
.delete-row-btn:hover {
    background: #FF4D6D22 !important;
    border-color: #FF4D6D !important;
    box-shadow: 0 0 8px #FF4D6D44 !important;
}

/* Gallery: fixed 200×200 thumbnails */
#hist_gallery img {
    width: 200px !important;
    height: 200px !important;
    object-fit: cover !important;
}

/* History Dataframe dark theme */
#hist_table .table-wrap { background: #080F1D !important; border: 1px solid #1A3050 !important; border-radius: 8px !important; }
#hist_table table { font-family: 'Share Tech Mono', monospace !important; font-size: 0.82rem !important; }
#hist_table thead th { background: #0A1F3C !important; color: #00FFB2 !important; border-bottom: 1px solid #1A3050 !important; text-transform: uppercase !important; letter-spacing: 0.08em !important; font-size: 0.74rem !important; padding: 10px 14px !important; }
#hist_table tbody td { background: #080F1D !important; color: #E8F4FD !important; border-bottom: 1px solid #0D1A2E !important; padding: 9px 14px !important; font-family: 'Share Tech Mono', monospace !important; }
#hist_table tbody tr:hover td { background: #0A1F3C88 !important; }
#hist_table tbody td:last-child { color: #FF4D6D !important; cursor: pointer !important; font-weight: bold !important; letter-spacing: 0.05em !important; }
#hist_table tbody td:last-child:hover { color: #FF8FA3 !important; text-shadow: 0 0 8px #FF4D6D88 !important; }
"""

# Build the interface
with gr.Blocks(css=CUSTOM_CSS, title="Face Recognition System") as demo:

    # Header
    gr.HTML("""
        <div class="app-header">
            <div class="app-title">⬡ FACE RECOGNITION SYSTEM</div>
            <div class="app-subtitle">
                FaceNet · VGGFace2 · SVM · 98.18% Accuracy · LFW Dataset
            </div>
        </div>
    """)

    # Stats bar
    gr.HTML(f"""
        <div style="display:flex; gap:24px; padding:16px 24px;
                    background:#080F1D; border-bottom:1px solid #1A3050;
                    font-family:'Share Tech Mono',monospace; font-size:0.78rem;">
            <span style="color:#00FFB2">◈ MODEL: SVM (RBF)</span>
            <span style="color:#4A8FA8">|</span>
            <span style="color:#00B4D8">◈ BACKBONE: InceptionResnetV1</span>
            <span style="color:#4A8FA8">|</span>
            <span style="color:#FFD60A">◈ EMBEDDINGS: 512-DIM</span>
            <span style="color:#4A8FA8">|</span>
            <span style="color:#FF4D6D">◈ CLASSES: {len(idx2label)}</span>
            <span style="color:#4A8FA8">|</span>
            <span style="color:#A9FF6B">◈ TEST ACC: 98.18%</span>
            <span style="color:#4A8FA8">|</span>
            <span style="color:#888888">◈ DEVICE: {DEVICE.upper()}</span>
        </div>
    """)

    # TOP-LEVEL TABS
    with gr.Tabs():

        # IMAGE TAB
        with gr.TabItem("🖼  Image Recognition"):
            with gr.Row():

                # Left column: input
                with gr.Column(scale=1, elem_classes=["panel"]):
                    gr.HTML("""
                        <div style="padding:16px 20px 8px; font-family:'Share Tech Mono',monospace;
                                    color:#00FFB2; font-size:0.85rem; letter-spacing:0.15em;">
                            ▸ INPUT IMAGE
                        </div>
                    """)

                    img_input = gr.Image(
                        label="Upload or drag an image",
                        type="numpy",
                        elem_classes=["upload-box"],
                        height=320,
                    )

                    top_k_slider = gr.Slider(
                        minimum=3, maximum=MAX_TOP_K, value=DEFAULT_TOP_K, step=1,
                        label="Top-K candidates to show",
                        info="How many identity candidates to display per face"
                    )

                    run_btn = gr.Button(
                        "⬡  IDENTIFY FACES",
                        variant="primary",
                        elem_classes=["primary-btn"]
                    )

                    status_md = gr.HTML(
                        '<div class="status-bar">Ready — upload an image to begin</div>'
                    )

                    gr.HTML("""
                        <div style="padding:12px 20px; font-size:0.78rem;
                                    color:#4A8FA8; font-family:'Share Tech Mono',monospace;
                                    border-top:1px solid #1A3050; margin-top:8px;">
                            TIP: Works best with clear frontal face photos.<br>
                            Multiple faces in one image are supported.
                        </div>
                    """)

                # Right column: outputs
                with gr.Column(scale=2):
                    with gr.Tabs():

                        with gr.TabItem("🖼  Annotated Image"):
                            img_output = gr.Image(
                                label="Detected Faces with Bounding Boxes",
                                type="numpy",
                                height=420,
                            )

                        with gr.TabItem("📊  Confidence Bars"):
                            conf_plot = gr.Plot(label="Top-K Confidence per Face")

                        with gr.TabItem("🎯  Radar Chart"):
                            radar_plot = gr.Plot(label="Identity Confidence Radar")

                        with gr.TabItem("👤  Face Crops"):
                            strip_plot = gr.Plot(label="Detected Face Crops")

                        with gr.TabItem("📋  Summary"):
                            results_md = gr.Markdown(
                                value="*Results will appear here after processing...*",
                                elem_classes=["results-md"]
                            )

        # VIDEO TAB
        with gr.TabItem("🎬  Video Recognition"):
            with gr.Row():

                # Left column: video input + controls
                with gr.Column(scale=1, elem_classes=["panel"]):
                    gr.HTML("""
                        <div style="padding:16px 20px 8px; font-family:'Share Tech Mono',monospace;
                                    color:#00FFB2; font-size:0.85rem; letter-spacing:0.15em;">
                            ▸ INPUT VIDEO
                        </div>
                    """)

                    video_input = gr.Video(
                        label="Upload a video file",
                        elem_classes=["upload-box"],
                    )

                    video_top_k = gr.Slider(
                        minimum=1, maximum=MAX_TOP_K, value=3, step=1,
                        label="Top-K candidates per face",
                    )

                    frame_interval = gr.Slider(
                        minimum=0.1, maximum=5.0, value=0.1, step=0.1,
                        label="Sample every N seconds",
                        info="Lower = more accurate but slower"
                    )

                    min_conf = gr.Slider(
                        minimum=10, maximum=95, value=40, step=5,
                        label="Minimum recognition confidence % to draw/count",
                        info="Faces below this recognition confidence are ignored"
                    )

                    video_run_btn = gr.Button(
                        "⬡  ANALYZE VIDEO",
                        variant="primary",
                        elem_classes=["primary-btn"]
                    )

                    video_status = gr.HTML(
                        '<div class="status-bar">Ready — upload a video to begin</div>'
                    )

                    gr.HTML("""
                        <div style="padding:12px 20px; font-size:0.78rem;
                                    color:#4A8FA8; font-family:'Share Tech Mono',monospace;
                                    border-top:1px solid #1A3050; margin-top:8px;">
                            TIP: Shorter clips (&lt;2 min) process faster.<br>
                            Supported: mp4, avi, mov, mkv
                        </div>
                    """)

                # Right column: video outputs
                with gr.Column(scale=2):
                    with gr.Tabs():

                        with gr.TabItem("🎬  Annotated Video"):
                            video_output = gr.Video(
                                label="Video with Face Annotations",
                                height=480
                            )

                        with gr.TabItem("📊  Timeline & Stats"):
                            video_chart = gr.Plot(label="Detection Timeline")

                        with gr.TabItem("📋  Report"):
                            video_report = gr.Markdown(
                                value="*Upload a video and click Analyze to see who appears and when.*",
                                elem_classes=["results-md"]
                            )

        # HISTORY TAB
        with gr.TabItem("🗄  History"):
            with gr.Row():
                hist_stats = gr.Markdown(
                    "*Click Refresh to load history.*",
                    elem_classes=["results-md"]
                )

            with gr.Row():
                person_dd = gr.Dropdown(
                    choices=["All"],
                    value="All",
                    label="Filter by person",
                    interactive=True,
                    scale=3,
                )
                refresh_btn = gr.Button(
                    "⟳  REFRESH",
                    variant="secondary",
                    scale=1,
                )
                delete_person_btn = gr.Button(
                    "🗑  DELETE PERSON",
                    variant="stop",
                    scale=1,
                )
                clear_all_btn = gr.Button(
                    "⚠  CLEAR ALL",
                    variant="stop",
                    scale=1,
                )
                export_btn = gr.Button(
                    "⬇  EXPORT DATASET",
                    variant="secondary",
                    scale=1,
                )

            export_file = gr.File(
                label="Dataset ZIP — click to download",
                visible=False,
            )

            hist_gallery = gr.Gallery(
                label="Stored Face Images",
                show_label=True,
                columns=6,
                height=480,
                object_fit="cover",
                elem_id="hist_gallery",
            )

            hist_table = gr.Dataframe(
                value=[],
                headers=["#", "Person", "Confidence", "Source", "Timestamp", "Delete"],
                datatype=["number", "str", "str", "str", "str", "str"],
                interactive=False,
                wrap=True,
                elem_id="hist_table",
            )

            shown_ids_state = gr.State([])

            refresh_btn.click(
                fn=load_history,
                inputs=[person_dd],
                outputs=[hist_stats, hist_gallery, hist_table, person_dd, shown_ids_state],
            )

            person_dd.change(
                fn=load_history,
                inputs=[person_dd],
                outputs=[hist_stats, hist_gallery, hist_table, person_dd, shown_ids_state],
            )

            delete_person_btn.click(
                fn=handle_delete_person,
                inputs=[person_dd],
                outputs=[hist_stats, hist_gallery, hist_table, person_dd, shown_ids_state],
            )

            clear_all_btn.click(
                fn=handle_clear_all,
                inputs=[],
                outputs=[hist_stats, hist_gallery, hist_table, person_dd, shown_ids_state],
            )

            hist_table.select(
                fn=handle_table_select,
                inputs=[shown_ids_state, person_dd],
                outputs=[hist_stats, hist_gallery, hist_table, person_dd, shown_ids_state],
            )

            def handle_export():
                zip_path = db.export_dataset_zip()
                return gr.File(value=zip_path, visible=True)

            export_btn.click(
                fn=handle_export,
                inputs=[],
                outputs=[export_file],
            )

    # How it works section
    gr.HTML("""
        <div style="padding:20px 24px 8px; font-family:'Share Tech Mono',monospace;
                    color:#00B4D8; font-size:0.82rem; letter-spacing:0.12em;
                    border-top:1px solid #1A3050; margin-top:16px;">
            ▸ HOW IT WORKS
        </div>
    """)

    gr.HTML(f"""
        <div style="display:flex; gap:0; padding:0 24px 24px;">
            <div style="flex:1; padding:16px; background:#080F1D;
                        border:1px solid #1A3050; border-right:none;">
                <div style="color:#00FFB2; font-size:1.5rem; margin-bottom:8px;">①</div>
                <div style="color:#00FFB2; font-weight:600; font-size:0.9rem;">DETECT</div>
                <div style="color:#4A8FA8; font-size:0.8rem; margin-top:4px;">
                    MTCNN locates and aligns every face in the image to 160×160px
                </div>
            </div>
            <div style="flex:1; padding:16px; background:#080F1D;
                        border:1px solid #1A3050; border-right:none;">
                <div style="color:#FFD60A; font-size:1.5rem; margin-bottom:8px;">②</div>
                <div style="color:#FFD60A; font-weight:600; font-size:0.9rem;">EMBED</div>
                <div style="color:#4A8FA8; font-size:0.8rem; margin-top:4px;">
                    FaceNet (InceptionResnetV1) encodes each face into a 512-dim vector
                </div>
            </div>
            <div style="flex:1; padding:16px; background:#080F1D;
                        border:1px solid #1A3050; border-right:none;">
                <div style="color:#FF4D6D; font-size:1.5rem; margin-bottom:8px;">③</div>
                <div style="color:#FF4D6D; font-weight:600; font-size:0.9rem;">CLASSIFY</div>
                <div style="color:#4A8FA8; font-size:0.8rem; margin-top:4px;">
                    SVM (RBF, C=10) maps the embedding to one of {len(idx2label)} identities
                </div>
            </div>
            <div style="flex:1; padding:16px; background:#080F1D; border:1px solid #1A3050;">
                <div style="color:#A9FF6B; font-size:1.5rem; margin-bottom:8px;">④</div>
                <div style="color:#A9FF6B; font-weight:600; font-size:0.9rem;">VISUALIZE</div>
                <div style="color:#4A8FA8; font-size:0.8rem; margin-top:4px;">
                    Top-K predictions displayed with confidence scores and charts
                </div>
            </div>
        </div>
    """)

    # Wire up image button
    run_btn.click(
        fn=handle_click,
        inputs=[img_input, top_k_slider],
        outputs=[img_output, conf_plot, radar_plot, strip_plot, results_md, status_md]
    )

    img_input.change(
        fn=lambda _: '<div class="status-bar" style="color:#FFD60A;">'
                     'Image loaded — click Identify</div>',
        inputs=[img_input],
        outputs=[status_md]
    )

    # Wire up video button
    video_run_btn.click(
        fn=handle_video_click,
        inputs=[video_input, video_top_k, frame_interval, min_conf],
        outputs=[video_output, video_chart, video_report, video_status]
    )

    video_input.change(
        fn=lambda _: '<div class="status-bar" style="color:#FFD60A;">'
                     'Video loaded — click Analyze</div>',
        inputs=[video_input],
        outputs=[video_status]
    )


# Launch
if __name__ == "__main__":
    demo.launch(
        server_name=SERVER_NAME,
        server_port=SERVER_PORT,
        share=SHARE,
        show_error=True,
        favicon_path=None,
    )
