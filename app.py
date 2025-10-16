import streamlit as st
import cv2
from ultralytics import YOLO
import tempfile
import os
import subprocess
from pathlib import Path
from collections import defaultdict
import numpy as np
import time
import torch
import json
from datetime import datetime
from PIL import Image, ImageOps
import unicodedata
import difflib
import base64
import io
import textwrap

# ---------- LAYOUT CONFIG ----------
st.set_page_config(page_title="Object Detection", layout="wide")

MAX_CONTENT_WIDTH = 1400

# Enhanced CSS with light blue theme and better styling
st.markdown(
    f"""
    <style>
    /* Main container styling */
    .reportview-container .main .block-container {{
        max-width: {MAX_CONTENT_WIDTH}px;
        padding-left: 2rem;
        padding-right: 2rem;
    }}
    .block-container {{
        max-width: {MAX_CONTENT_WIDTH}px;
    }}
    
    /* Global font styling - consistent medium size */
    .stMarkdown, .stText, p, div {{
        font-size: 16px !important;
    }}
    
    h1 {{
        font-size: 42px !important;
        color: #1565c0 !important;
        font-weight: 700 !important;
    }}
    
    h2 {{
        font-size: 32px !important;
        color: #1976d2 !important;
        font-weight: 600 !important;
    }}
    
    h3 {{
        font-size: 24px !important;
        color: #1e88e5 !important;
        font-weight: 600 !important;
    }}
    
    /* Detection results container */
    .detection-grid {{
        display: flex;
        flex-wrap: wrap;
        gap: 20px;
        margin: 20px 0;
        padding: 20px;
        background: rgba(255, 255, 255, 0.85);
        border-radius: 15px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
    }}
    
    .detection-item {{
        display: flex;
        flex-direction: column;
        align-items: center;
        width: 140px;
        padding: 15px;
        background: white;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s;
    }}
    
    .detection-item:hover {{
        transform: translateY(-5px);
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.15);
    }}
    
    .detection-image {{
        width: 100px;
        height: 100px;
        border-radius: 50%;
        object-fit: cover;
        margin-bottom: 12px;
        border: 3px solid #2196f3;
    }}
    
    .detection-name {{
        font-size: 16px !important;
        font-weight: 600;
        color: #1565c0;
        text-align: center;
        margin-bottom: 8px;
        word-wrap: break-word;
        max-width: 120px;
    }}
    
    .detection-count {{
        font-size: 20px !important;
        font-weight: 700;
        color: #ef5350;
        text-align: center;
        background: #ffebee;
        padding: 6px 12px;
        border-radius: 20px;
    }}
    
    /* Meta comp styling - unchanged */
    .meta-strip-scroll {{
        overflow-x: auto;
        -webkit-overflow-scrolling: touch;
    }}
    .meta-card {{
        box-shadow: 0 6px 18px rgba(0,0,0,0.35);
        border-radius: 10px;
    }}
    
    /* Info boxes */
    .stInfo {{
        background-color: rgba(255, 255, 255, 0.9) !important;
        border-left: 4px solid #2196f3 !important;
    }}
    
    .stSuccess {{
        background-color: rgba(255, 255, 255, 0.9) !important;
        border-left: 4px solid #4caf50 !important;
    }}
    
    .stWarning {{
        background-color: rgba(255, 255, 255, 0.9) !important;
        border-left: 4px solid #ff9800 !important;
    }}
    
    .stError {{
        background-color: rgba(255, 255, 255, 0.9) !important;
        border-left: 4px solid #f44336 !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# Try to locate ffmpeg automatically on non-Windows systems; keep the Windows hardcoded path
FFMPEG_PATH = os.environ.get("FFMPEG_PATH")
if not FFMPEG_PATH:
    if os.name == "nt":
        # Default Windows path (can be overridden with FFMPEG_PATH env var)
        FFMPEG_PATH = r"D:\\ffmpeg-8.0\\bin\\ffmpeg.exe"
    else:
        # On Linux/macOS try to find ffmpeg in PATH
        from shutil import which
        ff = which("ffmpeg")
        if ff:
            FFMPEG_PATH = ff
        else:
            # fallback to just 'ffmpeg' which may still work if installed
            FFMPEG_PATH = "ffmpeg"
IMAGES_DIR = Path("image")
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

# Cookie file used by yt-dlp for authenticated downloads
COOKIE_FILE = Path("youtube.com_cookies.txt")

# ---------- Helpers ----------
def normalize_text(s: str):
    if s is None:
        return ""
    s = str(s).strip().lower()
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if ch.isalnum())

def find_image_for_class(class_name: str, images_dir: Path):
    if not images_dir.exists() or not images_dir.is_dir():
        return None
    target_norm = normalize_text(class_name)
    files = [f for f in images_dir.iterdir() if f.is_file()]
    stems = {f.stem: f for f in files}
    for stem, path in stems.items():
        if normalize_text(stem) == target_norm:
            return path
    for stem, path in stems.items():
        sn = normalize_text(stem)
        if target_norm in sn or sn in target_norm:
            return path
    stem_norm_list = [normalize_text(s) for s in stems.keys()]
    close = difflib.get_close_matches(target_norm, stem_norm_list, n=1, cutoff=0.6)
    if close:
        for orig_stem, path in stems.items():
            if normalize_text(orig_stem) == close[0]:
                return path
    return None

def format_file_mtime(path: str):
    try:
        ts = os.path.getmtime(path)
        dt = datetime.fromtimestamp(ts)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return None

def parse_upload_date_from_meta(meta):
    if not isinstance(meta, dict):
        return None
    ud = meta.get("upload_date")
    if ud:
        try:
            if isinstance(ud, str) and len(ud) == 8 and ud.isdigit():
                dt = datetime.strptime(ud, "%Y%m%d")
                return dt.strftime("%Y-%m-%d")
        except Exception:
            pass
    ts = meta.get("timestamp") or meta.get("upload_date_timestamp")
    if ts:
        try:
            ts = int(ts)
            dt = datetime.fromtimestamp(ts)
            return dt.strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            pass
    possible = ["upload_date_iso", "upload_date_utc"]
    for p in possible:
        if p in meta:
            try:
                return str(meta[p])
            except:
                pass
    return None

def download_youtube_video(url):
    temp_dir = tempfile.gettempdir()
    video_tmp = os.path.join(temp_dir, f"yt_video_{int(time.time())}.mp4")
    audio_tmp = os.path.join(temp_dir, f"yt_audio_{int(time.time())}.m4a")
    out_path = os.path.join(temp_dir, f"yt_fixed_{int(time.time())}.mp4")
    title = "Unknown title"
    uploader = "Unknown uploader"
    upload_date = None
    # If a cookies file exists in workspace, pass it to yt-dlp so signed-in videos / bot checks work
    cookies_path = Path("youtube.com_cookies.txt")
    yt_base = ["yt-dlp"]
    if cookies_path.exists():
        yt_base += ["--cookies", str(cookies_path.resolve())]

    try:
        out = subprocess.check_output(yt_base + ["-j", url], stderr=subprocess.DEVNULL)
        meta = json.loads(out)
        title = meta.get("title", title)
        uploader = meta.get("uploader") or meta.get("uploader_id") or uploader
        upload_date = parse_upload_date_from_meta(meta)
    except Exception:
        pass
    try:
        # download video+audio using the same base (may include --cookies)
        subprocess.run(
            yt_base + [
                "-f", "bestvideo[height<=360][ext=mp4]/bestvideo[height<=360]/best[ext=mp4]/best",
                "-o", video_tmp,
                url
            ],
            check=True,
            timeout=300
        )
        subprocess.run(
            yt_base + [
                "-f", "bestaudio[ext=m4a]/bestaudio",
                "-o", audio_tmp,
                url
            ],
            check=True,
            timeout=180
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ดาวน์โหลด YouTube ไม่สำเร็จ: {e}")
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"คำสั่ง yt-dlp หมดเวลา (timeout): {e}")
    if not os.path.exists(video_tmp) or os.path.getsize(video_tmp) < 1000:
        raise RuntimeError("ดาวน์โหลดวิดีโอไม่สำเร็จหรือไฟล์เสีย")
    if not os.path.exists(audio_tmp) or os.path.getsize(audio_tmp) < 1000:
        raise RuntimeError("ดาวน์โหลด audio ไม่สำเร็จหรือไฟล์เสีย")
    try:
        subprocess.run([
            FFMPEG_PATH,
            "-y",
            "-i", str(Path(video_tmp).resolve()),
            "-i", str(Path(audio_tmp).resolve()),
            "-c:v", "libx264",
            "-c:a", "aac",
            "-movflags", "+faststart",
            str(Path(out_path).resolve())
        ], check=True)
    except subprocess.CalledProcessError as e:
        cmd_str = " ".join(e.cmd) if hasattr(e, "cmd") else str(e)
        raise RuntimeError(f"แปลงวิดีโอด้วย ffmpeg ไม่สำเร็จ\nคำสั่งที่ล้มเหลว:\n{cmd_str}")
    try:
        if os.path.exists(video_tmp):
            os.remove(video_tmp)
        if os.path.exists(audio_tmp):
            os.remove(audio_tmp)
    except:
        pass
    return out_path, title, uploader, upload_date

def load_image_for_streamlit(path: Path):
    p = Path(path)
    if not p.exists():
        return ("ERROR", f"file not found: {p}")
    try:
        with open(p, "rb") as fh:
            im = Image.open(fh)
            im.load()
            if im.mode != "RGB":
                try:
                    im = im.convert("RGB")
                except Exception:
                    pass
            return im
    except Exception as e_pil:
        try:
            data = p.read_bytes()
            arr = np.frombuffer(data, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError("cv2.imdecode returned None")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return img
        except Exception as e_cv:
            return ("ERROR", f"PIL error: {e_pil}  |  CV fallback error: {e_cv}")

def pil_to_base64_png(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b = buf.getvalue()
    return base64.b64encode(b).decode("ascii")

# ---------- Meta comp renderer (unchanged) ----------
def render_meta_comp(order_list, thumb_dim=72, gap_px=12, title="Meta comp แนะนำ"):
    items_html = []
    for name in order_list:
        p = find_image_for_class(name, IMAGES_DIR)
        if p:
            loaded = load_image_for_streamlit(p)
            if isinstance(loaded, tuple) and loaded[0] == "ERROR":
                initials = "".join([w[0].upper() for w in name.split() if w])[:2]
                item_html = f'<div style="width:{thumb_dim}px; margin-right:{gap_px}px; text-align:center;"><div style="width:{thumb_dim}px; height:{thumb_dim}px; border-radius:50%; background:#444; display:flex; align-items:center; justify-content:center; color:#fff; font-weight:600;">{initials}</div><div style="font-size:12px; margin-top:6px; color:#ddd;">{name}</div></div>'
            else:
                if isinstance(loaded, Image.Image):
                    pil = loaded
                else:
                    pil = Image.fromarray(loaded)
                thumb = ImageOps.fit(pil, (thumb_dim, thumb_dim), Image.LANCZOS)
                b64 = pil_to_base64_png(thumb)
                item_html = f'<div style="width:{thumb_dim}px; margin-right:{gap_px}px; text-align:center;"><img src="data:image/png;base64,{b64}" style="width:{thumb_dim}px; height:{thumb_dim}px; border-radius:50%; object-fit:cover; display:block; margin-left:auto; margin-right:auto; box-shadow:0 2px 6px rgba(0,0,0,0.5);" /><div style="font-size:12px; margin-top:6px; color:#ddd;">{name}</div></div>'
        else:
            initials = "".join([w[0].upper() for w in name.split() if w])[:2]
            item_html = f'<div style="width:{thumb_dim}px; margin-right:{gap_px}px; text-align:center;"><div style="width:{thumb_dim}px; height:{thumb_dim}px; border-radius:50%; background:#444; display:flex; align-items:center; justify-content:center; color:#fff; font-weight:600;">{initials}</div><div style="font-size:12px; margin-top:6px; color:#ddd;">{name}</div></div>'
        items_html.append(item_html)

    strip_html = f'''<div class="meta-card" style="margin-top:18px; padding:14px; border-radius:10px; background: linear-gradient(90deg, rgba(40,40,48,0.95), rgba(30,30,40,0.9));">
  <div style="display:flex; align-items:center; gap:16px;">
    <div style="min-width:160px;">
      <div style="font-size:16px; font-weight:700; color:#fff; margin-bottom:6px;">{title}</div>
      <div style="font-size:12px; color:#b9c0d6;">แนะนำทีม meta ที่เข้ากัน</div>
    </div>
    <div class="meta-strip-scroll" style="display:flex; align-items:center; overflow-x:auto; padding-bottom:4px;">
      {''.join(items_html)}
    </div>
  </div>
</div>'''
    clean = textwrap.dedent(strip_html).lstrip()
    st.markdown(clean, unsafe_allow_html=True)


def handle_image_uploads():
    uploaded = st.file_uploader(
        "อัปโหลดรูปสำหรับแม็ปชื่อคลาส (optional) — จะถูกบันทึกในโฟลเดอร์ image/ :",
        type=["png","jpg","jpeg","webp","bmp"],
        accept_multiple_files=True
    )
    if uploaded:
        saved = []
        for file in uploaded:
            dest = IMAGES_DIR / file.name
            try:
                with open(dest, "wb") as f:
                    f.write(file.read())
                saved.append(dest.name)
            except Exception as e:
                st.warning(f"ไม่สามารถบันทึกรูป {file.name}: {e}")
        if saved:
            st.success(f"บันทึกรูป: {', '.join(saved)}")


def handle_cookie_upload():
    """Minimal cookie file uploader: save uploaded text file as `youtube.com_cookies.txt` without diagnostics."""
    uploaded = st.file_uploader("(Optional) อัปโหลดไฟล์ cookies.txt (สำหรับวิดีโอที่ต้องล็อกอิน)", type=["txt"], accept_multiple_files=False, key="cookie_upload_min")
    if uploaded is not None:
        try:
            data = uploaded.read()
            with open(COOKIE_FILE, "wb") as fh:
                fh.write(data)
            st.success("บันทึกไฟล์คุกกี้ (youtube.com_cookies.txt) เรียบร้อยแล้ว")
        except Exception as e:
            st.error(f"ไม่สามารถบันทึกไฟล์คุกกี้: {e}")


def handle_cookie_paste():
    """Minimal cookie paste box: allow pasting cookies.txt content and save to `youtube.com_cookies.txt`."""
    return


def show_images_list():
    files = sorted([f for f in IMAGES_DIR.iterdir() if f.is_file()], key=lambda x: x.name)
    if not files:
        st.info(f"ไม่มีไฟล์ในโฟลเดอร์ `{IMAGES_DIR}` — โปรดวางรูปหรืออัปโหลดผ่านตัวเลือกด้านบน\nตัวอย่างชื่อไฟล์ที่ควรจะใช้งานได้: person.jpg, cat.png, motorcycle.webp")
        return
    with st.expander("รูปที่พบในโฟลเดอร์ image/ (คลิกเพื่อเปิด/ปิด)", expanded=False):
        THUMB_DIM = 80
        GAP_PX = 10
        cols_per_row = 6
        cols = None
        for idx, f in enumerate(files):
            if idx % cols_per_row == 0:
                cols = st.columns(cols_per_row)
            col = cols[idx % cols_per_row]
            loaded = load_image_for_streamlit(f)
            if isinstance(loaded, tuple) and loaded[0] == "ERROR":
                col.write(f"(ไม่สามารถโหลด: {f.name})")
            else:
                try:
                    if isinstance(loaded, Image.Image):
                        pil = loaded
                    else:
                        pil = Image.fromarray(loaded)
                    thumb = ImageOps.fit(pil, (THUMB_DIM, THUMB_DIM), Image.LANCZOS)
                    b64 = pil_to_base64_png(thumb)
                    html = f'<div style="margin:{GAP_PX}px; text-align:center;"><img src="data:image/png;base64,{b64}" style="width:{THUMB_DIM}px; height:{THUMB_DIM}px; object-fit:cover; border-radius:6px; display:block; margin-left:auto; margin-right:auto;" /><div style="font-size:12px; margin-top:4px; word-break:break-word; max-width:{THUMB_DIM}px; margin-left:auto; margin-right:auto;">{f.name}</div></div>'
                    clean = textwrap.dedent(html).lstrip()
                    col.markdown(clean, unsafe_allow_html=True)
                except Exception:
                    col.write(f"(ไม่สามารถแสดง: {f.name})")

# ---------- NEW: Render detection results in horizontal grid ----------
def render_detection_results(label_count):
    """Render detection results using the existing CSS classes for consistent layout.
    Build small per-row HTML using the .detection-grid and .detection-item classes defined in the top CSS
    so images, names and count badges align consistently.
    """
    entries = sorted(label_count.items(), key=lambda x: x[1], reverse=True)
    if not entries:
        st.info("ไม่พบผลการตรวจจับ")
        return

    per_row = 6
    rows = [entries[i:i+per_row] for i in range(0, len(entries), per_row)]
    for row in rows:
        items = []
        for label, count in row:
            p = find_image_for_class(label, IMAGES_DIR)
            if p:
                loaded = load_image_for_streamlit(p)
                if isinstance(loaded, tuple) and loaded[0] == "ERROR":
                    initials = "".join([w[0].upper() for w in label.split() if w])[:2]
                    img_html = f'<div style="width:100px; height:100px; border-radius:50%; background:#90caf9; display:flex; align-items:center; justify-content:center; color:#fff; font-weight:700; font-size:32px; border:3px solid #2196f3; margin:0 auto;">{initials}</div>'
                else:
                    try:
                        if isinstance(loaded, Image.Image):
                            pil = loaded
                        else:
                            pil = Image.fromarray(loaded)
                        thumb = ImageOps.fit(pil, (100,100), Image.LANCZOS)
                        b64 = pil_to_base64_png(thumb)
                        img_html = f'<img src="data:image/png;base64,{b64}" class="detection-image" />'
                    except Exception:
                        initials = "".join([w[0].upper() for w in label.split() if w])[:2]
                        img_html = f'<div style="width:100px; height:100px; border-radius:50%; background:#90caf9; display:flex; align-items:center; justify-content:center; color:#fff; font-weight:700; font-size:32px; border:3px solid #2196f3; margin:0 auto;">{initials}</div>'
            else:
                initials = "".join([w[0].upper() for w in label.split() if w])[:2]
                img_html = f'<div style="width:100px; height:100px; border-radius:50%; background:#90caf9; display:flex; align-items:center; justify-content:center; color:#fff; font-weight:700; font-size:32px; border:3px solid #2196f3; margin:0 auto;">{initials}</div>'

            item_html = (
                f'<div class="detection-item" style="width:140px;">'
                f'{img_html}'
                f'<div class="detection-name">{label}</div>'
                f'<div class="detection-count">{count} ครั้ง</div>'
                '</div>'
            )
            items.append(item_html)

        row_html = '<div class="detection-grid">' + ''.join(items) + '</div>'
        clean = textwrap.dedent(row_html).strip()
        st.markdown(clean, unsafe_allow_html=True)

# ---------- Main ----------
def main():
    st.title("Object Detection - 1 Frame Every 5 Seconds")
    st.write("ตรวจจับ 1 เฟรมทุก 5 วินาทีในวิดีโอ — แสดงชื่อคลิป, ผู้อัปโหลด, วัน/เวลาที่อัปโหลด และรูปของแต่ละคลาส")

    model_path = "best.pt"

    # Minimal cookie input (file upload + paste) — no diagnostics shown
    handle_cookie_upload()
    handle_cookie_paste()

    handle_image_uploads()
    show_images_list()

    option = st.radio("เลือกวิธีอัปโหลดวิดีโอ", ["อัปโหลดไฟล์", "ลิงก์ YouTube"])
    video_path = None
    video_title = None
    video_uploader = None
    video_upload_date = None
    temp_uploaded_file_path = None

    if option == "อัปโหลดไฟล์":
        uploaded_file = st.file_uploader("เลือกไฟล์วีดีโอ...", type=["mp4", "avi", "mov", "mkv"])
        if uploaded_file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_input:
                temp_input.write(uploaded_file.read())
                temp_uploaded_file_path = temp_input.name
                video_path = temp_uploaded_file_path
                video_title = uploaded_file.name
                video_uploader = "ผู้ใช้ (uploaded)"
                video_upload_date = format_file_mtime(temp_uploaded_file_path)

    elif option == "ลิงก์ YouTube":
        yt_url = st.text_input("ใส่ลิงก์ YouTube")
        if yt_url:
            try:
                video_path, video_title, video_uploader, video_upload_date = download_youtube_video(yt_url)
                st.success("ดาวน์โหลดวิดีโอจาก YouTube เสร็จแล้ว ✅")
            except Exception as e:
                st.error(str(e))
                return

    if not video_path:
        st.info("ยังไม่มีวิดีโอ ให้เลือกอัปโหลดหรือใส่ลิงก์ YouTube เพื่อเริ่มการตรวจจับ")
        return

    if video_title:
        st.markdown(f"**ชื่อคลิป:** {video_title}")
    if video_uploader:
        st.markdown(f"**ผู้อัปโหลด:** {video_uploader}")
    if video_upload_date:
        st.markdown(f"**วันที่อัปโหลด:** {video_upload_date}")
    else:
        st.markdown(f"**วันที่อัปโหลด:** ไม่ทราบ")

    model = YOLO(model_path)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    use_half = torch.cuda.is_available()
    st.text(f"Device: {device}  |  Use FP16: {use_half}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error("ไม่สามารถเปิดวิดีโอได้ โปรดตรวจสอบไฟล์หรือ URL")
        return

    orig_fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    if width == 0 or height == 0:
        st.error("ไม่สามารถอ่านขนาดวิดีโอได้")
        cap.release()
        return

    step = max(1, orig_fps * 5)
    output_fps = 10

    MAX_DETECT_DIM = 320
    max_orig_dim = max(width, height)
    if max_orig_dim > MAX_DETECT_DIM:
        scale = MAX_DETECT_DIM / max_orig_dim
        detect_w = max(1, int(width * scale))
        detect_h = max(1, int(height * scale))
    else:
        detect_w = width
        detect_h = height
        scale = 1.0

    output_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, output_fps, (width, height))

    label_count = defaultdict(int)
    progress_bar = st.progress(0.0)
    status_text = st.empty()
    frame_display = st.image(np.zeros((height, width, 3), dtype=np.uint8), use_container_width=True)

    frame_idx = 0
    processed = 0
    total_steps = max(1, (total_frames // step) if total_frames > 0 else 1)

    try:
        dummy = np.zeros((detect_h, detect_w, 3), dtype=np.uint8)
        _ = model(dummy, device=device, half=use_half, verbose=False)
    except Exception:
        pass

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx % step == 0:
            processed += 1
            progress = min(1.0, processed / float(total_steps))
            progress_bar.progress(progress)
            status_text.text(f"Processing frame {frame_idx}/{total_frames} (Detected steps {processed}/{total_steps})")
            if scale != 1.0:
                small_frame = cv2.resize(frame, (detect_w, detect_h))
            else:
                small_frame = frame
            try:
                results = model(small_frame, device=device, half=use_half, verbose=False)
            except TypeError:
                results = model(small_frame, verbose=False)
            except Exception:
                results = []
            for result in results:
                try:
                    xyxy = None
                    confs = None
                    clss = None
                    if hasattr(result, "boxes") and hasattr(result.boxes, "xyxy"):
                        try:
                            xyxy = result.boxes.xyxy.cpu().numpy()
                            confs = result.boxes.conf.cpu().numpy()
                            clss = result.boxes.cls.cpu().numpy()
                        except Exception:
                            pass
                    if xyxy is None:
                        try:
                            data = getattr(result.boxes, "data", None)
                            if data is not None:
                                arr = np.array(data)
                                if arr.size > 0 and arr.shape[1] >= 6:
                                    xyxy = arr[:, :4].astype(float)
                                    confs = arr[:, 4].astype(float)
                                    clss = arr[:, 5].astype(float)
                        except Exception:
                            pass
                    if xyxy is None:
                        try:
                            boxes_obj = result.boxes.cpu().numpy()
                            rows = []
                            confs_list = []
                            cls_list = []
                            for box in boxes_obj:
                                try:
                                    x1, y1, x2, y2 = box.xyxy[0]
                                    conf = float(box.conf[0])
                                    cl = int(box.cls[0])
                                except Exception:
                                    arr = np.array(box).ravel()
                                    if arr.size >= 6:
                                        x1, y1, x2, y2, conf, cl = arr[:6]
                                    else:
                                        continue
                                rows.append([float(x1), float(y1), float(x2), float(y2)])
                                confs_list.append(float(conf))
                                cls_list.append(int(cl))
                            if len(rows) > 0:
                                xyxy = np.array(rows)
                                confs = np.array(confs_list)
                                clss = np.array(cls_list)
                        except Exception:
                            pass
                    if xyxy is not None and confs is not None and clss is not None:
                        scale_x = width / float(detect_w)
                        scale_y = height / float(detect_h)
                        for i in range(len(xyxy)):
                            x1_s, y1_s, x2_s, y2_s = xyxy[i]
                            conf = float(confs[i])
                            cls_id = int(clss[i])
                            if conf > 0.5:
                                x1 = int(x1_s * scale_x)
                                y1 = int(y1_s * scale_y)
                                x2 = int(x2_s * scale_x)
                                y2 = int(y2_s * scale_y)
                                class_name = model.names[cls_id] if cls_id in model.names else str(cls_id)
                                label_text = f"{class_name} {conf:.2f}"
                                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 3)
                                cv2.putText(frame, label_text, (x1, max(15, y1) - 5),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                                label_count[class_name] += 1
                    else:
                        try:
                            for box in result.boxes.data:
                                x1, y1, x2, y2, conf, cls = box
                                conf = float(conf)
                                cls = int(cls)
                                if conf > 0.5:
                                    class_name = model.names[cls] if cls in model.names else str(cls)
                                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 3)
                                    cv2.putText(frame, f"{class_name} {conf:.2f}", (int(x1), max(15, int(y1)) - 5),
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                                    label_count[class_name] += 1
                        except Exception:
                            pass
                except Exception:
                    pass
            out.write(frame)
            frame_display.image(frame, channels="BGR", use_container_width=True)

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    st.subheader("สรุปผลการ Detect")
    if label_count:
        render_detection_results(label_count)
    else:
        st.info("ไม่พบวัตถุที่มี confidence > threshold ในเฟรมที่ตรวจจับ")

    if label_count:
        top_label, top_count = max(label_count.items(), key=lambda x: x[1])
        st.markdown(f"### ตัวละครที่มีการใช้มากที่สุด : **{top_label}** ({top_count} ครั้ง)")
    else:
        st.info("ไม่มีหัวข้อเด่น")

    # Meta comp
    meta_order = ["zigg", "malphite", "sivir", "shen", "braum", "twistedfate", "javaniv", "ryze", "janna"]
    render_meta_comp(meta_order, thumb_dim=72, gap_px=10, title="Meta comp แนะนำ")

    st.success("Object Detection Completed ✅")

    try:
        with open(output_path, "rb") as f:
            st.download_button("📥 ดาวน์โหลดวิดีโอผลลัพธ์", f, file_name="result.mp4")
    except Exception as e:
        st.warning(f"ไม่สามารถเปิดไฟล์ผลลัพธ์เพื่อดาวน์โหลด: {e}")

    # ลบไฟล์ทั้งหมดเพื่อประหยัดพื้นที่
    try:
        if video_path and os.path.exists(video_path):
            os.remove(video_path)
            st.info(f"✅ ลบไฟล์ input video แล้ว")
        if temp_uploaded_file_path and os.path.exists(temp_uploaded_file_path):
            os.remove(temp_uploaded_file_path)
            st.info(f"✅ ลบไฟล์ temp upload แล้ว")
        if output_path and os.path.exists(output_path):
            os.remove(output_path)
            st.info(f"✅ ลบไฟล์ output video แล้ว")
    except Exception as e:
        st.warning(f"⚠️ ไม่สามารถลบไฟล์บางส่วนได้: {e}")

if __name__ == "__main__":
    main()